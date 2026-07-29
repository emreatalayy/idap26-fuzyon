"""CPU inference latency/memory benchmark for the edge-deployment claim.
Measures single-window (batch=1) inference latency and model memory footprint
for UGF vs the plain-fusion (Hybrid) baseline on Candanedo's channel count.
"""
import time
import numpy as np
import torch
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import EvidentialModalityFusion, build_model, count_params

torch.set_num_threads(1)  # single-core, representative of a constrained edge device
L, C = 20, 5
groups = [[c] for c in range(C)]

def bench(model, n=200, warmup=20):
    x = torch.randn(1, L, C)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000)
    return np.mean(times), np.std(times), np.percentile(times, 95)

ugf = EvidentialModalityFusion(C, n_classes=2, modality_groups=groups)
hyb = build_model("hybrid", C, "cls")

for name, m in [("UGF", ugf), ("Plain fusion (Hybrid)", hyb)]:
    mean_ms, std_ms, p95_ms = bench(m)
    n_params = count_params(m)
    mem_kb = n_params * 4 / 1024  # float32
    print(f"{name:24s} params={n_params:7,d}  mem={mem_kb:7.1f} KB  "
          f"latency={mean_ms:.3f}+-{std_ms:.3f} ms  p95={p95_ms:.3f} ms  single-core CPU")
