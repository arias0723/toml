"""Shared setup for every notebook of the Black Carbon proxy portfolio.

This is the starter notebook's sections 0-5 turned into a module, so every notebook
uses exactly the same data, time features, split, target transform and metrics.

Differences from the starter:
- it reads the clean file (Report-2-BlackCarbon-proxy-data-clean.csv): dates are already
  ISO timestamps, the copied UFP blocks are already removed, and there are no missing values,
  so the date parsing and block-blanking code is not needed;
- RESULTS is also saved to results.csv so Part E can collect the numbers from every module.

The split (70 / 15 / 15, chronological, no shuffling) is unchanged.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, KFold, GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import clone

SEED = 42
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "Report-2-BlackCarbon-proxy-data-clean.csv"
RESULTS_PATH = HERE / "results.csv"

plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
np.set_printoptions(precision=4, suppress=True)

TARGET = "BC"
FEATURES = ["UFP", "PM10", "PM2.5", "PM1", "NO", "NO2", "NOx", "O3", "SO2", "CO", "T", "RH"]
TIME_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
ALL_FEATURES = FEATURES + TIME_FEATURES

USE_LOG_TARGET = True   # decided in Part 0.1 (01_part0_common_core.ipynb)


def check(label, ok):
    print(f"{'✓' if ok else '✗'}  {label}")


# ---------------------------------------------------------------- data
def load_data(path=DATA_PATH):
    df = pd.read_csv(path, sep=";", parse_dates=["date"]).set_index("date").sort_index()
    assert not df.index.duplicated().any()
    # same cleaning rule as the starter (no-op on the clean file, kept for safety)
    df = df.dropna(subset=[TARGET])
    df[FEATURES] = df[FEATURES].interpolate(method="time", limit=3)
    df = df.dropna(subset=FEATURES)
    # continuous segments (no gap > 1 h): needed for lagged features and sequence models
    df["segment"] = (df.index.to_series().diff() != pd.Timedelta("1h")).cumsum()
    return df


def add_time_features(d):
    d = d.copy()
    hour = d.index.hour + d.index.minute / 60
    dow = d.index.dayofweek
    d["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    d["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    d["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return d


df = add_time_features(load_data())

# ---------------------------------------------------------------- split (do not change)
n = len(df)
i_train, i_val = int(0.70 * n), int(0.85 * n)
train, val, test = df.iloc[:i_train], df.iloc[i_train:i_val], df.iloc[i_val:]
dev = pd.concat([train, val])          # training + validation, in time order (never the test set)


def target(d):
    y = d[TARGET].values
    return np.log(np.clip(y, 1e-3, None)) if USE_LOG_TARGET else y


def to_bc(y):
    """Back-transform predictions to BC units."""
    return np.exp(y) if USE_LOG_TARGET else y


X_train, X_val, X_test = train[ALL_FEATURES].values, val[ALL_FEATURES].values, test[ALL_FEATURES].values
y_train, y_val, y_test = target(train), target(val), target(test)

# standardisation fitted on the TRAINING data only
scaler = StandardScaler().fit(X_train)
Xs_train, Xs_val, Xs_test = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

tscv = TimeSeriesSplit(n_splits=5)


def cols(names, feature_list=ALL_FEATURES):
    """Column indices of `names` inside a feature list."""
    return [feature_list.index(c) for c in names]


# ---------------------------------------------------------------- metrics
RESULTS = []


def evaluate(name, y_true_t, y_pred_t, split="val", train_time=None, notes="", module=""):
    """Metrics in BC units. y_true_t, y_pred_t are in the (possibly log) training space."""
    yt, yp = to_bc(np.asarray(y_true_t)), to_bc(np.asarray(y_pred_t))
    row = dict(module=module, model=name, split=split,
               RMSE=np.sqrt(mean_squared_error(yt, yp)),
               MAE=mean_absolute_error(yt, yp),
               R2=r2_score(yt, yp),
               train_time_s=train_time, notes=notes)
    RESULTS.append(row)
    return row


def results_table():
    return pd.DataFrame(RESULTS).round(4)


def save_results(module):
    """Replace this module's rows in results.csv with the current RESULTS."""
    new = pd.DataFrame([r for r in RESULTS if r["module"] == module])
    if RESULTS_PATH.exists():
        old = pd.read_csv(RESULTS_PATH, dtype={"module": str})   # keep "0" as text, not the number 0
        old = old[old["module"] != module]
        new = pd.concat([old, new], ignore_index=True)
    new.round(5).to_csv(RESULTS_PATH, index=False)


# ---------------------------------------------------------------- validation protocols (Part 0.3)
def compare_protocols(model, X, y, index, n_splits=5, seed=SEED):
    """Evaluate the SAME model under six validation protocols (metrics in BC units)."""
    weeks = (index - index[0]).days // 7
    spring = index.month <= 6
    protocols = {
        "1. Shuffled K-fold (random)":           KFold(n_splits, shuffle=True, random_state=seed).split(X),
        "2. Blocked by week K-fold":             GroupKFold(n_splits).split(X, y, groups=weeks),
        "3. Contiguous K-fold (no shuffle)":     KFold(n_splits, shuffle=False).split(X),
        "4. Forward chaining (TimeSeriesSplit)": TimeSeriesSplit(n_splits).split(X),
        "5. Train Jan-Apr -> test Jul-Oct":      [(np.where(spring)[0], np.where(~spring)[0])],
        "6. Train Jul-Oct -> test Jan-Apr":      [(np.where(~spring)[0], np.where(spring)[0])],
    }
    rows = []
    for name, splits in protocols.items():
        yt_all, yp_all = [], []
        for tr, te in splits:
            m = clone(model).fit(X[tr], y[tr])
            yt_all.append(y[te]); yp_all.append(m.predict(X[te]))
        yt, yp = to_bc(np.concatenate(yt_all)), to_bc(np.concatenate(yp_all))
        rows.append(dict(protocol=name, RMSE=np.sqrt(mean_squared_error(yt, yp)), R2=r2_score(yt, yp)))
    return pd.DataFrame(rows).set_index("protocol").round(3)


# ---------------------------------------------------------------- sequences (Module D4)
def make_windows(X, y, segments, window):
    """Past `window` hours -> y at the last hour. Windows crossing a gap are skipped."""
    idx = [i for i in range(window - 1, len(X)) if segments[i - window + 1] == segments[i]]
    X_seq = np.stack([X[i - window + 1:i + 1] for i in idx])
    return X_seq.astype(np.float32), y[idx].astype(np.float32), np.array(idx)


def timer():
    t0 = time.perf_counter()
    return lambda: time.perf_counter() - t0
