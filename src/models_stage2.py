"""Stage 2 models. Kept out of models.py so that file stays byte-identical to the
one that produced the published results.

LateFusionAvg is the non-evidential competitor to UGF: same per-modality encoder
geometry, different fusion rule (probability average instead of Dirichlet evidence
accumulation) and no evidential machinery. It still exposes a per-modality signal
-- the predictive entropy H(p_m) -- so the localization comparison against
Delta-u is like-for-like rather than "UGF has a signal and the baselines do not".
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LateFusionAvg(nn.Module):
    """Late fusion by probability averaging over independently supervised heads.

    Encoder geometry is copied from EvidentialModalityFusion so the only thing
    that differs is the fusion rule. Objective: sum_m BCE(logit_m, y), i.e. every
    head is trained to be a competent standalone classifier. That is what makes
    H(p_m) interpretable as *that modality's own* confidence; a head trained only
    to contribute to an average would not support that reading.
    """

    def __init__(self, in_ch: int, d: int = 64, modality_groups=None):
        super().__init__()
        self.groups = (modality_groups if modality_groups is not None
                       else [[c] for c in range(in_ch)])
        self.encs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(len(g), 32, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(32),
                nn.Conv1d(32, d, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(d),
            ) for g in self.groups])
        self.heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.ReLU(),
                          nn.Linear(d // 2, 1)) for _ in self.groups])

    def modality_logits(self, x):                    # [B, L, C] -> [B, M]
        outs = []
        for gi, g in enumerate(self.groups):
            h = self.encs[gi](x[:, :, g].transpose(1, 2)).mean(-1)
            outs.append(self.heads[gi](h).squeeze(-1))
        return torch.stack(outs, dim=1)

    def forward(self, x):                            # [B, L, C] -> [B, 1] logit
        # fused probability is the mean of the per-modality probabilities; it is
        # returned as a logit so common.predict()'s sigmoid readout still applies
        p = torch.sigmoid(self.modality_logits(x)).mean(dim=1).clamp(1e-6, 1 - 1e-6)
        return torch.log(p / (1 - p)).unsqueeze(-1)

    @torch.no_grad()
    def modality_entropy(self, x):                   # [B, L, C] -> [B, M], nats
        """Per-modality predictive entropy: the Delta-u competitor."""
        p = torch.sigmoid(self.modality_logits(x)).clamp(1e-6, 1 - 1e-6)
        return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
