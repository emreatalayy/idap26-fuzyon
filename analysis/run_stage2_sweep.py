"""Stage 2 fault sweep: the same analysis as Stage 1, on ugf_nodrop and lf_avg.

Written to stage2_out/ so stage1_raw.json is left intact.
"""
from pathlib import Path

import stage1_analysis as S

OUT = Path(__file__).resolve().parent / "out" / "stage2_out"
OUT.mkdir(parents=True, exist_ok=True)

r = S.run_stage1(models=["ugf_nodrop", "lf_avg"],
                 datasets=["candanedo", "uci864"], out_dir=str(OUT))
S.summarize(r)
