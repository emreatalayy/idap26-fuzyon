"""Dataset loaders -> windowed tensors for every experimental task.

Design notes
------------
* Chronological (never random) splits -> no temporal leakage.
* Missing values: time interpolation then ffill/bfill.
* Sharjah is a coarse Chronograf export (361 points/room, ~11.4 h spacing, Jan-Jun 2024);
  occupancy is a *proxy* obtained by thresholding the per-room Motion state at its
  train-set median. Reported honestly as a low-resolution validation task.
* Candanedo: canonical minute-level splits (datatraining / datatest / datatest2).
"""
import glob
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SH = os.path.join(ROOT, "data", "sharjah_repo")
CAND = os.path.join(ROOT, "data", "candanedo")

CAND_MODS = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
ROOMS = ["Lab", "Kitchen", "Mailroom"]


# ----------------------------- helpers -----------------------------
def _load_series(path):
    df = pd.read_csv(path)
    df.columns = ["time", "value"]
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.set_index("time")["value"]


def _find(folder, needle):
    for p in glob.glob(os.path.join(SH, folder, "*.csv")):
        if needle.lower() in os.path.basename(p).lower():
            return p
    return None


def _fill(s):
    return s.interpolate(method="time").ffill().bfill()


def _windows(X, y, L, horizon=0):
    T = len(X)
    Xs, ys = [], []
    for i in range(0, T - L - horizon + 1):
        Xs.append(X[i:i + L])
        ys.append(y[i + L - 1 + horizon])
    return np.asarray(Xs, np.float32), np.asarray(ys)


# ----------------------------- Sharjah frames -----------------------------
def sharjah_room_frame():
    """Aligned per-room frame on the shared 361-point grid: Temp, Hum, Motion per room + energy."""
    frames = {}
    energy = _fill(_load_series(_find("Watt W", "GENERAL")))
    for room in ROOMS:
        t = _fill(_load_series(_find("Temperature", room)))
        h = _fill(_load_series(_find("Humidity", room)))
        mfile = _find("Motion", "Lab Motion") if room == "Lab" else _find("Motion", room)
        m = _fill(_load_series(mfile))
        df = pd.DataFrame({"temp": t, "hum": h, "motion": m})
        df["energy"] = energy.reindex(df.index)
        df["energy"] = _fill(df["energy"])
        df["hour"] = df.index.hour + df.index.minute / 60.0
        frames[room] = df.dropna()
    return frames


# ----------------------------- Task: Candanedo occupancy -----------------------------
def candanedo_task(modalities, L=20):
    """modalities: list subset of CAND_MODS. Returns splits dict."""
    def load(split):
        df = pd.read_csv(os.path.join(CAND, split + ".txt"))
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date").reset_index(drop=True)

    tr = load("datatraining")
    te1 = load("datatest")
    te2 = load("datatest2")

    cols = list(modalities)
    # scaler fit on training portion only
    mu = tr[cols].mean().values
    sd = tr[cols].std().values + 1e-8

    def make(df):
        X = ((df[cols].values - mu) / sd).astype(np.float32)
        y = df["Occupancy"].values.astype(np.float32)
        return _windows(X, y, L)

    Xtr_full, ytr_full = make(tr)
    n = len(Xtr_full)
    cut = int(n * 0.85)
    Xtr, ytr = Xtr_full[:cut], ytr_full[:cut]
    Xva, yva = Xtr_full[cut:], ytr_full[cut:]
    Xt1, yt1 = make(te1)
    Xt2, yt2 = make(te2)
    return {
        "in_ch": len(cols), "task": "cls", "L": L,
        "train": (Xtr, ytr), "val": (Xva, yva),
        "tests": {"datatest": (Xt1, yt1), "datatest2": (Xt2, yt2)},
        "pos_weight": float((ytr == 0).sum() / max((ytr == 1).sum(), 1)),
    }


# ----------------------------- Task: Sharjah occupancy proxy -----------------------------
def sharjah_occupancy_task(modalities, L=6):
    """modalities subset of {'temp','hum','energy'}. Per-room pooled, chronological split."""
    frames = sharjah_room_frame()
    tr_X, tr_y, va_X, va_y, te_X, te_y = [], [], [], [], [], []
    # global scaler fit on pooled train regions
    train_stack = []
    for room, df in frames.items():
        n = len(df)
        a = int(n * 0.7)
        train_stack.append(df[list(modalities)].values[:a])
    stack = np.vstack(train_stack)
    mu = stack.mean(0)
    sd = stack.std(0) + 1e-8

    for room, df in frames.items():
        n = len(df)
        a, b = int(n * 0.7), int(n * 0.85)
        thr = df["motion"].values[:a]
        med = np.median(thr)
        y = (df["motion"].values > med).astype(np.float32)
        X = ((df[list(modalities)].values - mu) / sd).astype(np.float32)
        Xw, yw = _windows(X, y, L)
        # window index k corresponds to original last-step index k+L-1
        last = np.arange(len(Xw)) + (L - 1)
        m_tr = last < a
        m_va = (last >= a) & (last < b)
        m_te = last >= b
        tr_X.append(Xw[m_tr]); tr_y.append(yw[m_tr])
        va_X.append(Xw[m_va]); va_y.append(yw[m_va])
        te_X.append(Xw[m_te]); te_y.append(yw[m_te])

    Xtr, ytr = np.concatenate(tr_X), np.concatenate(tr_y)
    Xva, yva = np.concatenate(va_X), np.concatenate(va_y)
    Xte, yte = np.concatenate(te_X), np.concatenate(te_y)
    return {
        "in_ch": len(modalities), "task": "cls", "L": L,
        "train": (Xtr, ytr), "val": (Xva, yva),
        "tests": {"sharjah_test": (Xte, yte)},
        "pos_weight": float((ytr == 0).sum() / max((ytr == 1).sum(), 1)),
    }


# ----------------------------- Task: Sharjah energy regression -----------------------------
def sharjah_energy_task(modalities, L=6):
    """Predict building GENERAL Watt. modalities subset of {'temp','hum','time'}.

    Built independently of the occupancy/motion frames (which drop NaN-motion rows and
    would otherwise corrupt the energy tail). Uses the full 361-point grid: temp/hum from
    the 3 rooms + time-of-day features. Target = GENERAL Watt (log1p, z-scored; metrics on
    Watt scale).
    """
    # Build directly on the shared grid, independent of motion availability.
    energy_s = _fill(_load_series(_find("Watt W", "GENERAL")))
    idx = energy_s.index
    cols = {}
    for room in ROOMS:
        t = _fill(_load_series(_find("Temperature", room))).reindex(idx)
        h = _fill(_load_series(_find("Humidity", room))).reindex(idx)
        cols[f"temp_{room}"] = _fill(t).values
        cols[f"hum_{room}"] = _fill(h).values
    energy = energy_s.values
    hour = idx.hour + idx.minute / 60.0
    feat = pd.DataFrame(cols, index=idx)
    feat["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    groups = {
        "temp": [c for c in feat.columns if c.startswith("temp_")],
        "hum": [c for c in feat.columns if c.startswith("hum_")],
        "time": ["hour_sin", "hour_cos"],
    }
    use_cols = []
    for m in modalities:
        use_cols += groups[m]

    T = len(feat)
    a, b = int(T * 0.7), int(T * 0.85)
    Xmu = feat[use_cols].values[:a].mean(0)
    Xsd = feat[use_cols].values[:a].std(0) + 1e-8
    X = ((feat[use_cols].values - Xmu) / Xsd).astype(np.float32)

    ylog = np.log1p(energy)
    ymu, ysd = ylog[:a].mean(), ylog[:a].std() + 1e-8
    yz = ((ylog - ymu) / ysd).astype(np.float32)

    Xw, yw = _windows(X, yz, L)
    yw_watt = np.expm1(_windows(X, ylog, L)[1])  # true watt aligned to windows
    last = np.arange(len(Xw)) + (L - 1)
    m_tr, m_va, m_te = last < a, (last >= a) & (last < b), last >= b
    return {
        "in_ch": len(use_cols), "task": "reg", "L": L,
        "train": (Xw[m_tr], yw[m_tr]), "val": (Xw[m_va], yw[m_va]),
        "tests": {"sharjah_test": (Xw[m_te], yw[m_te])},
        "y_inverse": (float(ymu), float(ysd)),          # for z->log
        "y_watt_test": yw_watt[m_te],                   # ground-truth watts for test
    }


# ----------------------------- Task: UCI-864 Room Occupancy Estimation -----------------------------
UCI864 = os.path.join(ROOT, "data", "uci864", "Occupancy_Estimation.csv")
# five true modality *types*, several spatially-distributed nodes each
UCI_GROUPS = {
    "temp":  ["S1_Temp", "S2_Temp", "S3_Temp", "S4_Temp"],
    "light": ["S1_Light", "S2_Light", "S3_Light", "S4_Light"],
    "sound": ["S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound"],
    "co2":   ["S5_CO2", "S5_CO2_Slope"],
    "pir":   ["S6_PIR", "S7_PIR"],
}


def uci864_task(modalities, L=20, binary=True):
    """Room Occupancy Estimation (Singh et al., 2018): 30 s sampling, occupancy count 0-3.

    modalities: subset of UCI_GROUPS keys. binary=True -> occupied (count>0);
    binary=False -> 4-class count. Chronological 70/15/15 split, train-only scaling.
    Returns the same spec dict shape as the other tasks, plus `groups` (channel indices
    per modality) so modality-wise models/corruptions can address them.
    """
    df = pd.read_csv(UCI864)
    df["ts"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    df = df.sort_values("ts").reset_index(drop=True)
    cols, groups, k = [], [], 0
    for m in modalities:
        g = UCI_GROUPS[m]
        groups.append(list(range(k, k + len(g))))
        cols += g
        k += len(g)
    X = df[cols].values.astype(np.float32)
    cnt = df["Room_Occupancy_Count"].values.astype(int)
    y = (cnt > 0).astype(np.float32) if binary else cnt.astype(np.float32)

    # Day-wise split. A naive chronological 70/15/15 is degenerate here: the recording
    # covers 7 days of which 2017-12-24/25/26 and 2018-01-11 are entirely unoccupied
    # (holidays), so the last 15% contains no positive class at all. We therefore hold
    # out the LATEST days (2018-01-10/11) as test -- strictly after all training data,
    # so there is no temporal leakage into the test set -- and use 2017-12-23 as the
    # validation day; both contain occupied and vacant periods.
    day = df["ts"].dt.strftime("%Y-%m-%d").values
    test_days = {"2018-01-10", "2018-01-11"}
    val_days = {"2017-12-23"}
    is_te_row = np.isin(day, list(test_days))
    is_va_row = np.isin(day, list(val_days))
    is_tr_row = ~(is_te_row | is_va_row)

    mu, sd = X[is_tr_row].mean(0), X[is_tr_row].std(0) + 1e-8   # train-only scaling
    Xz = ((X - mu) / sd).astype(np.float32)
    Xw, yw = _windows(Xz, y, L)
    last = np.arange(len(Xw)) + (L - 1)
    # a window belongs to a split only if its ENTIRE span lies inside that split's days
    def span_all(mask):
        return np.array([mask[i:i + L].all() for i in range(len(Xw))])
    m_tr, m_va, m_te = span_all(is_tr_row), span_all(is_va_row), span_all(is_te_row)
    ytr = yw[m_tr]
    spec = {
        "in_ch": len(cols), "task": "cls", "L": L, "groups": groups,
        "train": (Xw[m_tr], ytr), "val": (Xw[m_va], yw[m_va]),
        "tests": {"uci_test": (Xw[m_te], yw[m_te])},
        "n_classes": 2 if binary else 4,
    }
    if binary:
        spec["pos_weight"] = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    return spec


# ----------------------------- Cross-dataset: common {Temp, Hum} -----------------------------
def cross_dataset_th(L=6):
    """Returns two occupancy datasets restricted to [Temp, Hum], each z-scored by its own
    train stats, for train-on-A / test-on-B generalization."""
    c = candanedo_task(["Temperature", "Humidity"], L=L)
    s = sharjah_occupancy_task(["temp", "hum"], L=L)
    return c, s
