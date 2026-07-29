"""Quick exploration of the two datasets: alignment, missingness, distributions."""
import glob, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SH = os.path.join(ROOT, "data", "sharjah_repo")


def load_series(path):
    df = pd.read_csv(path)
    df.columns = ["time", "value"]
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    return df


def find(folder, needle):
    for p in glob.glob(os.path.join(SH, folder, "*.csv")):
        if needle.lower() in os.path.basename(p).lower():
            return p
    return None


print("=== SHARJAH: per-room Temp/Humidity/Motion alignment ===")
rooms = ["Lab", "Kitchen", "Mailroom"]
for room in rooms:
    t = find("Temperature", room)
    h = find("Humidity", room)
    m = find("Motion", room if room != "Lab" else "Lab Motion")
    parts = []
    grids = {}
    for name, p in [("temp", t), ("hum", h), ("motion", m)]:
        if p is None:
            parts.append(f"{name}=MISSING")
            continue
        s = load_series(p)
        grids[name] = s
        na = s["value"].isna().mean()
        parts.append(f"{name} n={len(s)} na={na:.2f}")
    print(f"{room:10s} " + " | ".join(parts))
    if "temp" in grids and "motion" in grids:
        # check identical timestamp grid
        same = grids["temp"]["time"].equals(grids["motion"]["time"])
        print(f"           temp/motion same time grid: {same}")

print("\n=== SHARJAH: time grid spacing (Lab temp) ===")
s = load_series(find("Temperature", "Lab"))
diffs = s["time"].diff().dropna().dt.total_seconds() / 3600.0
print(f"  range {s['time'].min()} -> {s['time'].max()}")
print(f"  spacing hours: median={diffs.median():.2f} min={diffs.min():.2f} max={diffs.max():.2f} n={len(s)}")

print("\n=== SHARJAH: Motion state distribution (occupancy proxy) ===")
for room in rooms:
    m = find("Motion", room if room != "Lab" else "Lab Motion")
    if m:
        v = load_series(m)["value"].dropna()
        print(f"  {room:10s} min={v.min():.2f} med={v.median():.2f} mean={v.mean():.2f} max={v.max():.2f} "
              f"frac>0.5={np.mean(v>0.5):.2f} frac>median={np.mean(v>v.median()):.2f}")

print("\n=== SHARJAH: energy GENERAL Watt ===")
g = find("Watt W", "GENERAL")
if g:
    v = load_series(g)
    print(f"  n={len(v)} na={v['value'].isna().mean():.2f} "
          f"min={v['value'].min():.1f} med={v['value'].median():.1f} max={v['value'].max():.1f}")

print("\n=== CANDANEDO ===")
for split in ["datatraining", "datatest", "datatest2"]:
    df = pd.read_csv(os.path.join(ROOT, "data", "candanedo", split + ".txt"))
    df["date"] = pd.to_datetime(df["date"])
    dt = df["date"].diff().dropna().dt.total_seconds().median()
    print(f"  {split:14s} n={len(df)} dt_med={dt:.0f}s occ_rate={df['Occupancy'].mean():.2f} "
          f"range {df['date'].min()} -> {df['date'].max()}")
