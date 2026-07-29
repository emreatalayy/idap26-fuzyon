"""Fault sweep for the augmentation-matched control (lf_avg_drop).

Separate output dir so stage1_raw.json and stage2_out/ stay intact.
"""
from pathlib import Path

import stage1_analysis as S

OUT = Path(__file__).resolve().parent / "out" / "stage3_out"
OUT.mkdir(parents=True, exist_ok=True)

r = S.run_stage1(models=["lf_avg_drop"], datasets=["candanedo", "uci864"],
                 out_dir=str(OUT))
S.summarize(r)
