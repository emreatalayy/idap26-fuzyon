"""CNN, Transformer, and Hybrid CNN+Transformer encoders (thesis Section 2.3 architecture).

All models take input [B, L, C] (L = window length, C = channels/modalities) and emit
a single logit (classification) or scalar (regression). Kept small for CPU training.
"""
import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):  # x: [B, L, d]
        return x + self.pe[:, : x.size(1)]


class CNNEncoder(nn.Module):
    """Local temporal pattern extractor over sensor channels (thesis: CNN layers)."""
    def __init__(self, in_ch, d=64, k=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, k, padding=k // 2), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Conv1d(32, d, k, padding=k // 2), nn.ReLU(), nn.BatchNorm1d(d),
        )
        self.out_dim = d

    def forward(self, x):  # [B, L, C] -> [B, L, d]
        x = x.transpose(1, 2)          # [B, C, L]
        x = self.net(x)                # [B, d, L]
        return x.transpose(1, 2)       # [B, L, d]


class TransformerEncoder(nn.Module):
    """Self-attention over time / channels (thesis: transformer encoder layers)."""
    def __init__(self, in_ch, d=64, nhead=4, layers=2, ff=128, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(in_ch, d)
        self.pos = PositionalEncoding(d)
        enc = nn.TransformerEncoderLayer(d, nhead, ff, dropout, batch_first=True)
        self.tr = nn.TransformerEncoder(enc, layers)
        self.out_dim = d

    def forward(self, x):  # [B, L, C] -> [B, L, d]
        x = self.embed(x)
        x = self.pos(x)
        return self.tr(x)


class Head(nn.Module):
    def __init__(self, d, out=1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.ReLU(),
                                 nn.Dropout(0.1), nn.Linear(d // 2, out))

    def forward(self, x):  # pooled [B, d]
        return self.net(x)


def masked_mean(x):  # [B, L, d] -> [B, d]
    return x.mean(dim=1)


class CNNOnly(nn.Module):
    def __init__(self, in_ch, out=1, d=64):
        super().__init__()
        self.enc = CNNEncoder(in_ch, d)
        self.head = Head(d, out)

    def forward(self, x):
        return self.head(masked_mean(self.enc(x)))


class TransformerOnly(nn.Module):
    def __init__(self, in_ch, out=1, d=64):
        super().__init__()
        self.enc = TransformerEncoder(in_ch, d)
        self.head = Head(d, out)

    def forward(self, x):
        return self.head(masked_mean(self.enc(x)))


class HybridCNNTransformer(nn.Module):
    """CNN front-end (local patterns) -> Transformer encoder (long-range / cross-channel).

    This is the thesis Section 2.3 fusion backbone, preserved so a Grad-CAM++ /
    Attention-Rollout XAI layer can later be attached (out of scope for this paper).
    """
    def __init__(self, in_ch, out=1, d=64):
        super().__init__()
        self.cnn = CNNEncoder(in_ch, d)
        enc = nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True)
        self.pos = PositionalEncoding(d)
        self.tr = nn.TransformerEncoder(enc, 2)
        self.head = Head(d, out)

    def forward(self, x):
        h = self.cnn(x)          # [B, L, d] local features
        h = self.pos(h)
        h = self.tr(h)           # [B, L, d] contextualized
        return self.head(masked_mean(h))


class GatedFusion(nn.Module):
    """Attention-weighted modality fusion (addresses the fusion-dilution effect).

    Each modality (input channel) is encoded independently by a shared 1-D CNN into an
    embedding; a learned query attends over the per-modality embeddings, producing softmax
    gate weights that suppress uninformative/noisy channels before fusion. The gate weights
    are interpretable (mean weight per modality reveals which sensors the model relies on).
    """
    def __init__(self, in_ch, out=1, d=64, fixed_channel=None):
        super().__init__()
        self.in_ch = in_ch
        self.fixed_channel = fixed_channel  # if set, gate is hard one-hot on this channel
        self.enc = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Conv1d(32, d, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(d),
        )
        self.key = nn.Linear(d, d)
        self.query = nn.Parameter(torch.randn(d) * 0.1)
        self.d = d
        self.head = Head(d, out)
        self._last_gates = None

    def forward(self, x):  # [B, L, C]
        B, L, C = x.shape
        embs = []
        for c in range(C):
            xc = x[:, :, c:c + 1].transpose(1, 2)   # [B, 1, L]
            h = self.enc(xc).mean(-1)               # [B, d]
            embs.append(h)
        E = torch.stack(embs, dim=1)                # [B, C, d]
        if self.fixed_channel is not None:
            w = torch.zeros(B, C, device=x.device)
            w[:, self.fixed_channel] = 1.0          # sanity check: force gate on one modality
        else:
            att = (self.key(E) @ self.query) / math.sqrt(self.d)  # [B, C]
            w = torch.softmax(att, dim=1)           # [B, C] learned gate weights
        self._last_gates = w.detach()
        fused = (w.unsqueeze(-1) * E).sum(dim=1)     # [B, d]
        return self.head(fused)


class EvidentialModalityFusion(nn.Module):
    """UGF: Uncertainty-Gated Fusion via per-modality Dirichlet evidence.

    Each modality m is encoded independently and emits *non-negative evidence*
    e_m in R^K (softplus). Dirichlet alpha_m = e_m + 1, S_m = sum(alpha_m), and the
    per-modality epistemic uncertainty is u_m = K / S_m.

    Fusion is *evidence accumulation*: e_fused = sum_m e_m. This is the conjugate
    combination for Dirichlet opinions and yields automatic gating -- a modality that
    is uninformative or broken produces little evidence and therefore contributes
    little, with no learned query to underfit (cf. the failure of naive soft gating).

    u_m doubles as an interpretable, per-sample modality-trust weight, so the same
    quantity drives robustness AND explanation.
    """
    def __init__(self, in_ch, n_classes=2, d=64, modality_groups=None):
        super().__init__()
        # modality_groups: list of channel-index lists; default = one channel per modality
        self.groups = modality_groups if modality_groups is not None else [[c] for c in range(in_ch)]
        self.K = n_classes
        self.encs = nn.ModuleList()
        for g in self.groups:
            self.encs.append(nn.Sequential(
                nn.Conv1d(len(g), 32, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(32),
                nn.Conv1d(32, d, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(d),
            ))
        self.heads = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2),
                                                  nn.ReLU(), nn.Linear(d // 2, n_classes))
                                    for _ in self.groups])
        self._last = {}

    def forward(self, x):  # x: [B, L, C] -> fused evidence [B, K]
        ev_list = []
        for gi, g in enumerate(self.groups):
            xg = x[:, :, g].transpose(1, 2)            # [B, |g|, L]
            h = self.encs[gi](xg).mean(-1)             # [B, d]
            e = torch.nn.functional.softplus(self.heads[gi](h))  # evidence >= 0
            ev_list.append(e)
        E = torch.stack(ev_list, dim=1)                # [B, M, K]
        S_m = E.sum(-1) + self.K                       # [B, M]
        self._last = {"evidence": E.detach(),
                      "u": (self.K / S_m).detach(),    # per-modality uncertainty
                      "conf": (E.sum(-1) / S_m).detach()}
        return E.sum(dim=1)                            # accumulated evidence [B, K]

    def modality_uncertainty(self):
        return self._last.get("u")


def evidential_loss(evidence, y_onehot, lam=0.0):
    """Expected cross-entropy under Dirichlet + annealed KL regularizer (Sensoy et al.)."""
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    ce = (y_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1).mean()
    if lam <= 0:
        return ce
    # KL( Dir(alpha_tilde) || Dir(1) ) with evidence of the true class removed
    alpha_t = y_onehot + (1 - y_onehot) * alpha
    K = evidence.shape[1]
    St = alpha_t.sum(dim=1, keepdim=True)
    kl = (torch.lgamma(St).squeeze(1) - torch.lgamma(torch.tensor(float(K), device=evidence.device))
          - torch.lgamma(alpha_t).sum(dim=1)
          + ((alpha_t - 1) * (torch.digamma(alpha_t) - torch.digamma(St))).sum(dim=1)).mean()
    return ce + lam * kl


def build_model(kind, in_ch, task):
    out = 1
    if kind == "cnn":
        return CNNOnly(in_ch, out)
    if kind == "transformer":
        return TransformerOnly(in_ch, out)
    if kind == "hybrid":
        return HybridCNNTransformer(in_ch, out)
    if kind == "gated":
        return GatedFusion(in_ch, out)
    raise ValueError(kind)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
