# What Per-Modality Uncertainty Actually Measures in Multimodal Sensor Fusion

Code and experiments for the IDAP'26 conference paper. A 2x4 factorial ablation
(evidential UGF vs. non-evidential LF-avg, crossed with four training regimes)
on two public occupancy benchmarks, under a seven-fault sensor-failure model.
All data are public and real (not synthetic).

## Layout

```
kod/
  src/        experiment code: loaders, models, training suites, QA tools
  analysis/   checkpoint regeneration + fault-sweep analysis (the 2x4 ablation)
    out/      raw sweep outputs and reports (stage1_raw.json, reports, logs)
  ckpt/       trained checkpoints (.pt/.joblib + meta .json) + reproduction_audit.json
  results/    result JSONs from the original training suites
  data/       datasets (candanedo/, uci864/; sharjah_repo/ is legacy, unused by the paper)
  paper/      LaTeX source (paper_en.tex), tables/, figures/, dist/
```

## Datasets

1. **Candanedo room-occupancy benchmark** — Candanedo & Feldheim, *Energy and Buildings* 112 (2016).
   UCI `occupancy_detection` (`datatraining`/`datatest`/`datatest2`), minute-level, binary occupancy.
2. **UCI-864 room occupancy estimation** — Singh et al., IEEE Globecom Workshops (2018).
   30 s resolution, five sensor types over seven nodes (16 channels), occupant count binarized.

## Pipeline

```
# 1. original training suites (already run; outputs in results/)
python src/run.py                # core suite
python src/run_ugf.py            # UGF vs baselines (Candanedo)
python src/run_ugf_uci.py        # UGF on UCI-864
python src/run_control.py        # plain fusion + modality dropout control
# ... remaining run_*.py: classical baselines, gated fusion, reviewer controls

# 2. regenerate checkpoints with reproduction verification (CPU, ~1.5 h)
python analysis/checkpoints.py verify           # tier-1 sanity gate (seed 0)
python analysis/checkpoints.py generate         # stage-1 set + tier-2 audit
python analysis/checkpoints.py generate-stage2  # 2x4 ablation arms
python analysis/checkpoints.py audit            # writes ckpt/reproduction_audit.json

# 3. fault sweeps over the checkpoints (no retraining) -> analysis/out/
python analysis/stage1_analysis.py     # ugf, plain_fusion, plain_dropout, random_forest
python analysis/run_stage2_sweep.py    # ugf_nodrop, lf_avg
python analysis/run_stage3_sweep.py    # lf_avg_drop
python analysis/run_stage4_sweep.py    # ugf_aug, lf_avg_aug, ugf_augm, lf_avg_augm

# 4. reports from the sweeps
python analysis/stage1_tables.py
python analysis/stage2_tables.py

# 5. paper figure + QA
python src/make_fig_robust.py    # regenerates paper/figures/fig_robust.png
python src/cite_check.py         # bibitem/cite consistency
python src/lint_tex.py           # env/label/input/brace lint
python src/verify_refs.py        # bibliography vs Crossref
```

**Note:** the LaTeX tables under `paper/tables/` are **hand-maintained** after the
review round (reviewer-requested rows were merged in by hand). Do not overwrite
them from scripts; edit them directly and keep `paper_en.tex` consistent.

## Design choices (reproducibility)

- Chronological (never random) splits; standardization fit on train only — no leakage.
- Window length L=20 (both datasets); calibrated decision threshold chosen once on
  clean validation and held fixed across every fault condition.
- Seeds {0..11}; one seed controls init, shuffling, and tree randomness, so all
  comparisons are paired. Mean +/- std over 12 seeds. CPU-only.
- Checkpoint regeneration is gated by a two-tier reproduction check
  (`analysis/checkpoints.py`); the audit ships as `ckpt/reproduction_audit.json`.

## Paper

`paper/paper_en.tex` (IEEE conference, IDAP'26). Build with any TeX distribution:

```
cd paper && pdflatex paper_en.tex && pdflatex paper_en.tex
```
