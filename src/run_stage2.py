"""Stage 2 trainers: UGF without modality dropout, and LF-avg.

Both answer the question Stage 1 raised: Delta-u behaves like a "is this input
near zero" detector, which is exactly what mod_dropout=0.3 teaches. UGF-nodrop
removes that supervision; LF-avg keeps a per-modality signal but drops the
evidential machinery entirely.

The optimizer, schedule, batch size, early stopping and pos_weight all match
common.train_model so the comparison is not confounded by training setup.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common import DEVICE, set_seed          # noqa: E402
from models_stage2 import LateFusionAvg      # noqa: E402
from run_ugf import _aug_corrupt_batch, train_ugf   # noqa: E402


def train_ugf_nodrop(spec, seed):
    """Identical to the published UGF except mod_dropout=0 (no modality dropout)."""
    return train_ugf(spec, seed, mod_dropout=0.0)


def _aug_corrupt_batch_matched(xb, groups, p, gen):
    """Exposure-matched full-fault augmentation.

    run_ugf._aug_corrupt_batch draws p per SAMPLE and then picks ONE modality and
    ONE fault type, so per-modality corruption is p/M (0.06 at p=0.3, M=5) and
    per-modality dead exposure is p/(4M) = 0.015 -- 20x less dead than the dropout
    arm's 0.3. Comparing those two arms therefore confounds "which faults are
    taught" with "how much corruption is seen".

    Here the draw is per MODALITY, matching the dropout arm's total exposure
    (0.3 per modality), with the fault type uniform over the same four kinds
    (dead exposure 0.3/4 = 0.075). The four per-fault operations are copied
    verbatim from _aug_corrupt_batch so only the sampling scheme differs.
    """
    B, L, _ = xb.shape
    ramp = torch.linspace(0, 3.0, L).view(L, 1)
    hit = torch.rand(B, len(groups), generator=gen) < p
    kind = torch.randint(4, (B, len(groups)), generator=gen)
    for gi, g in enumerate(groups):
        gt = torch.tensor(g)
        for r in hit[:, gi].nonzero(as_tuple=True)[0]:
            k = int(kind[r, gi])
            if k == 0:
                xb[r][:, gt] = 0.0
            elif k == 1:
                xb[r][:, gt] += torch.randn(L, len(g), generator=gen) * 2.0
            elif k == 2:
                xb[r][:, gt] = xb[r][0, gt].expand(L, len(g))
            else:
                xb[r][:, gt] += ramp.expand(L, len(g))
    return xb


def train_ugf_aug_matched(spec, seed):
    """UGF, exposure-matched full-fault augmentation (arm 4)."""
    return train_ugf(spec, seed, aug=True, aug_fn=_aug_corrupt_batch_matched)


def train_lf_avg_aug_matched(spec, seed):
    """LF-avg, exposure-matched full-fault augmentation (arm 4)."""
    return train_lf_avg(spec, seed, mod_dropout=0.3, aug=True,
                        aug_fn=_aug_corrupt_batch_matched)


def train_ugf_aug(spec, seed):
    """UGF with full-fault augmentation (zero / noise / stuck / drift).

    This is run_ugf.py's existing aug=True branch, previously run on Candanedo
    only (results_ugf_aug.json). Here it is also run on UCI-864, and mirrored on
    LF-avg so the augmentation is not confounded with the architecture.
    """
    return train_ugf(spec, seed, aug=True)


def train_lf_avg_aug(spec, seed):
    """LF-avg with the SAME full-fault augmentation UGF gets."""
    return train_lf_avg(spec, seed, mod_dropout=0.3, aug=True)


def train_lf_avg_drop(spec, seed):
    """LF-avg with the SAME modality dropout UGF gets (p=0.3).

    Stage 2 showed the augmentation, not the evidential fusion, produces both the
    robustness and the u_m signal. Matching the augmentation is therefore the only
    way to read off what the architecture itself contributes.
    """
    return train_lf_avg(spec, seed, mod_dropout=0.3)


def train_lf_avg(spec, seed, epochs=80, batch=256, patience=12, mod_dropout=0.0,
                 aug=False, aug_fn=None):
    """Late fusion, average rule. Objective: sum_m BCE(logit_m, y).

    Early stopping tracks the same summed objective on validation, so the stopping
    rule is consistent with the training rule (as in common.train_model).

    mod_dropout > 0 zeroes whole modality groups at random per batch, byte-for-byte
    the same operation as train_ugf's non-aug branch and run_control's
    train_hybrid_dropout, so the three are augmentation-matched. At mod_dropout=0
    no RNG is drawn, so the original lf_avg stream is unchanged.
    """
    set_seed(seed)
    Xtr, ytr = spec["train"]
    Xva, yva = spec["val"]
    groups = spec.get("groups") or [[c] for c in range(spec["in_ch"])]
    gen = torch.Generator().manual_seed(seed)      # matches train_ugf's aug stream
    model = LateFusionAvg(spec["in_ch"], modality_groups=groups).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pw = (torch.tensor([spec["pos_weight"]], dtype=torch.float32)
          if spec.get("pos_weight") else None)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    yva_t = torch.tensor(yva, dtype=torch.float32)

    def per_head_loss(x, y):
        lg = model.modality_logits(x)                     # [B, M]
        return sum(loss_fn(lg[:, m], y) for m in range(lg.shape[1]))

    n = len(Xtr_t)
    best_val, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb = Xtr_t[idx]
            if aug:
                # run_ugf's own augmentation function, called directly rather than
                # reimplemented, so UGF and LF-avg see the identical corruption
                # distribution and the architecture is the only difference
                xb = (aug_fn or _aug_corrupt_batch)(xb.clone(), groups, mod_dropout, gen)
            elif mod_dropout > 0:
                xb = xb.clone()
                drop = torch.rand(len(xb), len(groups)) < mod_dropout
                for gi, g in enumerate(groups):
                    rows = drop[:, gi].nonzero(as_tuple=True)[0]
                    if len(rows):
                        xb[rows[:, None], :, torch.tensor(g)[None, :]] = 0.0
            opt.zero_grad()
            per_head_loss(xb, ytr_t[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = per_head_loss(Xva_t, yva_t).item()
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model
