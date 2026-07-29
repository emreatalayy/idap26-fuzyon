"""Fault sweep for the two full-fault augmentation arms (arm 3 and arm 4)."""
from pathlib import Path

import stage1_analysis as S

OUT = Path(__file__).resolve().parent / "out" / "stage4_out"
OUT.mkdir(parents=True, exist_ok=True)

r = S.run_stage1(models=["ugf_aug", "lf_avg_aug", "ugf_augm", "lf_avg_augm"],
                 datasets=["candanedo", "uci864"], out_dir=str(OUT))
S.summarize(r)
