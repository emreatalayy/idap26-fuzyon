"""Config registry: (name, dataset) -> the EXISTING training path, unchanged.

Why this module exists
----------------------
The original experiment scripts (run_ugf.py, run_ugf_uci.py, run_control.py,
run_control_uci.py) train models in-memory, write metrics to JSON and discard the
weights. Any inference-time analysis therefore needs the checkpoints regenerated.

This module is the PERMANENT seam for that. It does not reimplement any trainer:
every entry below calls the same function the original run called, with the same
hyperparameters, in the same order relative to seeding. Adding a Stage-2 config
(UGF-nodrop, LF-avg, gated, light-only) means adding one TRAINERS entry and one
PROBA branch -- not rebuilding this wall again.

The original scripts are deliberately left untouched: they produce the published
results JSONs and must stay byte-identical for provenance.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache

import numpy as np

_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import datasets as D                                   # noqa: E402
import run_control                                     # noqa: E402
import run_control_uci                                 # noqa: E402
import run_stage2                                      # noqa: E402
import run_ugf                                         # noqa: E402
from common import cls_metrics, predict, set_seed      # noqa: E402
from common import train_model as _common_train        # noqa: E402
from models import EvidentialModalityFusion, build_model  # noqa: E402
from sklearn.ensemble import RandomForestClassifier    # noqa: E402


# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------
DATASETS = {
    # modality order is load-bearing: it fixes the channel indices that
    # stage1_analysis.SPECS addresses. Verified against the CSV headers.
    "candanedo": {"mods": list(D.CAND_MODS), "test_key": "datatest2",
                  "loader": D.candanedo_task},
    "uci864": {"mods": ["temp", "light", "sound", "co2", "pir"],
               "test_key": "uci_test", "loader": D.uci864_task},
}


@lru_cache(maxsize=None)
def get_spec(dataset: str):
    """Same spec dict the original run built (windowing + train-only z-scoring)."""
    cfg = DATASETS[dataset]
    return cfg["loader"](cfg["mods"])


def get_split(dataset: str, split: str):
    """split in {'train', 'val', 'test'} -> (X, y), X standardized (N, L, C)."""
    spec = get_spec(dataset)
    if split == "test":
        return spec["tests"][DATASETS[dataset]["test_key"]]
    return spec[split]


# --------------------------------------------------------------------------
# trainers -- each one calls the original code path
# --------------------------------------------------------------------------
def _train_ugf(spec, dataset, seed):
    # run_ugf.train_ugf calls set_seed(seed) itself, exactly as in the original.
    return run_ugf.train_ugf(spec, seed)


def _train_plain_fusion(spec, dataset, seed):
    # run_ugf.py:168 / run_ugf_uci.py:76 -- set_seed then build then train.
    set_seed(seed)
    return _common_train(build_model("hybrid", spec["in_ch"], "cls"),
                         *spec["train"], *spec["val"], task="cls",
                         epochs=80, batch=256, pos_weight=spec.get("pos_weight"))


def _train_plain_dropout(spec, dataset, seed):
    # byte-identical functions in the two control scripts; call the one that
    # actually produced the published number for this dataset.
    mod = run_control if dataset == "candanedo" else run_control_uci
    return mod.train_hybrid_dropout(spec, seed)


def _train_random_forest(spec, dataset, seed):
    # run_ugf.py:156 / run_ugf_uci.py:68 -- RF is fit on train+val, flattened.
    Xtr, ytr = spec["train"]
    Xva, yva = spec["val"]
    Xf = np.concatenate([Xtr, Xva]).reshape(len(Xtr) + len(Xva), -1)
    yf = np.concatenate([ytr, yva]).astype(int)
    return RandomForestClassifier(n_estimators=300, random_state=seed,
                                  n_jobs=-1).fit(Xf, yf)


def _train_ugf_nodrop(spec, dataset, seed):
    return run_stage2.train_ugf_nodrop(spec, seed)


def _train_lf_avg(spec, dataset, seed):
    return run_stage2.train_lf_avg(spec, seed)


def _train_lf_avg_drop(spec, dataset, seed):
    return run_stage2.train_lf_avg_drop(spec, seed)


def _train_ugf_aug_matched(spec, dataset, seed):
    return run_stage2.train_ugf_aug_matched(spec, seed)


def _train_lf_avg_aug_matched(spec, dataset, seed):
    return run_stage2.train_lf_avg_aug_matched(spec, seed)


def _train_ugf_aug(spec, dataset, seed):
    return run_stage2.train_ugf_aug(spec, seed)


def _train_lf_avg_aug(spec, dataset, seed):
    return run_stage2.train_lf_avg_aug(spec, seed)


TRAINERS = {
    "ugf": _train_ugf,
    "plain_fusion": _train_plain_fusion,
    "plain_dropout": _train_plain_dropout,
    "random_forest": _train_random_forest,
    # ---- Stage 2 ----
    "ugf_nodrop": _train_ugf_nodrop,
    "lf_avg": _train_lf_avg,
    "lf_avg_drop": _train_lf_avg_drop,
    "ugf_aug": _train_ugf_aug,
    "lf_avg_aug": _train_lf_avg_aug,
    "ugf_augm": _train_ugf_aug_matched,
    "lf_avg_augm": _train_lf_avg_aug_matched,
    # still open: "gated", "light_only".
}


# --------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------
def proba(name: str, model, X: np.ndarray) -> np.ndarray:
    """(N, L, C) -> (N,) P(occupied), using each model's original readout."""
    if name == "random_forest":
        return model.predict_proba(X.reshape(len(X), -1))[:, 1]
    if name in ("ugf", "ugf_nodrop", "ugf_aug", "ugf_augm"):
        return run_ugf.ugf_predict(model, X)[0]     # alpha_1 / S
    return predict(model, X, "cls")                 # sigmoid(logit)


def model_factory(name: str, dataset: str):
    """Zero-arg callable returning an uninitialized torch model, for load_state_dict."""
    spec = get_spec(dataset)
    if name in ("ugf", "ugf_nodrop", "ugf_aug", "ugf_augm"):
        groups = spec.get("groups")
        return lambda: EvidentialModalityFusion(spec["in_ch"], 2, modality_groups=groups)
    if name in ("lf_avg", "lf_avg_drop", "lf_avg_aug", "lf_avg_augm"):
        from models_stage2 import LateFusionAvg
        return lambda: LateFusionAvg(spec["in_ch"], modality_groups=spec.get("groups"))
    if name in ("plain_fusion", "plain_dropout"):
        return lambda: build_model("hybrid", spec["in_ch"], "cls")
    if name == "gated":
        return lambda: build_model("gated", spec["in_ch"], "cls")
    raise KeyError(f"no torch factory for {name!r}")


def clean_f1(name: str, model, dataset: str) -> float:
    """Clean-condition test F1 at the fixed 0.5 threshold -- the published metric."""
    Xte, yte = get_split(dataset, "test")
    return float(cls_metrics(yte, proba(name, model, Xte))["f1"])


def train_config(name: str, dataset: str, seed: int):
    """Train one config via the original path. Returns (model, clean_f1)."""
    if name not in TRAINERS:
        raise KeyError(f"unknown config {name!r}; known: {sorted(TRAINERS)}")
    spec = get_spec(dataset)
    model = TRAINERS[name](spec, dataset, seed)
    return model, clean_f1(name, model, dataset)
