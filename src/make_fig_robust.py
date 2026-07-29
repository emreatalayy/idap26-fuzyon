"""Regenerate Fig. fig_robust with the plain-fusion+dropout control included.

Standalone on purpose: make_outputs_ugf.py predates the reviewer control and would
overwrite the hand-maintained tables if re-run.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
plt.rcParams.update({"font.size": 9, "figure.dpi": 200, "savefig.bbox": "tight"})

J = lambda f: json.load(open(os.path.join(RES, f)))
U, C = J("results_ugf.json"), J("results_ugf_uci.json")          # Candanedo / UCI-864
DC, DU = J("results_control.json"), J("results_control_uci.json")  # plain fusion + dropout

CORR = ["dropout", "noise", "stuck", "drift"]
CORR_LBL = {"dropout": "dead", "noise": "noise", "stuck": "stuck-at", "drift": "drift"}


def series(src, key):
    """F1 means over the four faults; src is either a *_ugf json or a control json."""
    rob = src["robust"][key] if key else src["robust"]
    return [rob[c]["f1_mean"] for c in CORR]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    panels = [("Candanedo", U, DC, "Light"), ("UCI-864", C, DU, "PIR")]
    for ax, (ds, src, ctl, dom) in zip(axes, panels):
        bars = [("RF", series(src, "rf")),
                ("Plain", series(src, "hybrid")),
                ("Plain+drop", series(ctl, None)),
                ("UGF", series(src, "ugf"))]
        x = np.arange(len(CORR)); w = 0.20
        for j, (lab, vals) in enumerate(bars):
            ax.bar(x + (j - 1.5) * w, vals, w, label=lab)
        ax.set_xticks(x); ax.set_xticklabels([CORR_LBL[c] for c in CORR], fontsize=8)
        ax.set_ylim(0, 1.18); ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_ylabel("F1"); ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"{ds} ({dom} faulted)", fontsize=9)
        if ds == "Candanedo":
            ax.legend(fontsize=7, ncol=4, loc="upper center", frameon=False,
                      columnspacing=1.0, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_robust.png")); plt.close(fig)
    print("wrote", os.path.join(FIG, "fig_robust.png"))


if __name__ == "__main__":
    main()
