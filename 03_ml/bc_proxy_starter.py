"""Black Carbon Proxy Portfolio - Starter script.

Same content as bc_proxy_starter.ipynb. Cells are marked with "# %%" so they can be
run one by one in VS Code, Spyder or PyCharm, or the whole file with: python bc_proxy_starter.py
Put Report-2-BlackCarbon-proxy-data.csv in the same folder.
"""

# %% [markdown]
# # Black Carbon Proxy Portfolio: Starter Notebook
#
# This notebook gives you a **common starting point**: loading the data, the time features, the chronological split, the metrics and the baselines.
#
# **Rules**
# - Do **not** change the split in Section 3. Everybody's results must be comparable.
# - Use the **validation** set (or `TimeSeriesSplit` on the training set) to choose models and hyperparameters.
# - Use the **test** set only once, at the end, in Part E.
# - Cells marked `# TODO` are for you to complete. Sections for modules you did not choose can be deleted.
#
# Run the notebook from top to bottom before submitting. It must run without errors.

# %% [markdown]
# ## 0. Setup

# %%
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression

SEED = 42
rng = np.random.default_rng(SEED)
plt.rcParams["figure.figsize"] = (10, 4)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# %% [markdown]
# ## 1. Load the data
#
# The file uses `;` as separator. Columns are renamed to short names used in the rest of the notebook:
#
# | In the file | In this notebook | Meaning |
# |---|---|---|
# | `BC` | `BC` | Black carbon concentration (**target**) |
# | `N_CPC` | `UFP` | Ultrafine particle number concentration (CPC) |
# | `PM-10`, `PM-2.5`, `PM-1.0` | `PM10`, `PM2.5`, `PM1` | Particulate matter mass |
# | `NO`, `NO2`, `NOX` | `NO`, `NO2`, `NOx` | Nitrogen oxides |
# | `O3`, `SO2`, `CO` | same | Other gases |
# | `TEMP`, `HUM` | `T`, `RH` | Temperature, relative humidity |

# %%
DATA_PATH = "Report-2-BlackCarbon-proxy-data.csv"   # <-- path to the dataset

RENAME = {"N_CPC": "UFP", "PM-10": "PM10", "PM-2.5": "PM2.5", "PM-1.0": "PM1",
          "NOX": "NOx", "TEMP": "T", "HUM": "RH"}

TARGET = "BC"
FEATURES = ["UFP", "PM10", "PM2.5", "PM1", "NO", "NO2", "NOx",
            "O3", "SO2", "CO", "T", "RH"]

raw = pd.read_csv(DATA_PATH, sep=";").rename(columns=RENAME)
print(raw.shape)
print(raw.head())

# %% [markdown]
# ### 1.1 Parsing the dates — a real data-quality problem (do not change)
#
# The `date` column mixes **two formats**. This typically happens when a file passes through a spreadsheet program:
#
# - if the first number is **greater than 12** (e.g. `23/7/19 10:00`), it is written **day/month/year**;
# - if the first number is **12 or less** (e.g. `8/1/19 0:00`), it is written **month/day/year** — so `8/1/19` is **1 August**, not 8 January.
#
# Evidence: read as day/month, "8 January" would have temperatures of 23–30 °C and "1 August" would have 6–12 °C. With the corrected parsing, temperatures follow the seasons and the series becomes (almost) continuous.
#
# *Question for your report:* what would have happened to the chronological split and to the hour/day features if we had parsed the dates naively?

# %%
def parse_mixed_dates(s, year=2019):
    # 'a/b/yy H:MM' -> if a > 12: day=a, month=b ; else: month=a, day=b
    date_part, time_part = s.str.split(" ", n=1).str[0], s.str.split(" ", n=1).str[1]
    ab = date_part.str.split("/", expand=True).astype(int)
    a, b = ab[0], ab[1]
    day = np.where(a > 12, a, b)
    month = np.where(a > 12, b, a)
    hour = time_part.str.split(":").str[0].astype(int)
    d = pd.to_datetime(pd.DataFrame({"year": year, "month": month, "day": day}))
    return (d + pd.to_timedelta(hour, unit="h")).dt.tz_localize("UTC")

df = raw.copy()
df["date"] = parse_mixed_dates(raw["date"])
df = df.sort_values("date").set_index("date")
assert not df.index.duplicated().any()

print("From", df.index.min(), "to", df.index.max())
print("Rows per month:", df.index.month.value_counts().sort_index().to_dict())
print("Mean temperature per month (sanity check):")
print(df.groupby(df.index.month)["T"].mean().round(1).to_dict())

gaps = df.index.to_series().diff()
print("\nGaps longer than 1 day:")
print(gaps[gaps > pd.Timedelta("1D")])

# %% [markdown]
# ### 1.2 Other data-quality issues (do not change)
#
# - **Copied values in `UFP`**: on 16, 17 and 19 October, the 12 values from 10:00–21:00 were copied onto the following 22:00–09:00. The code below detects such repeated 12-hour blocks and sets the copies to missing.
# - **NOx is (almost) a linear combination of NO and NO₂**: concentrations are given in µg/m³ with NOx expressed as NO₂, so NOx ≈ NO₂ + (46/30)·NO ≈ NO₂ + 1.53·NO. Check it yourself with a regression.
# - **Values like 0.5 (SO₂, NO) and 0.1 (CO)** on a few days are probably "below detection limit" substitutes.

# %%
def blank_repeated_blocks(series, block=12, max_lag=48):
    # Set to NaN any block of `block` consecutive values that exactly repeats an earlier block
    v = series.values.astype(float).copy()
    flagged = np.zeros(len(v), dtype=bool)
    for i in range(len(v) - block):
        for j in range(i + block, min(i + max_lag, len(v) - block + 1)):
            if np.array_equal(v[i:i + block], v[j:j + block]):
                flagged[j:j + block] = True
    out = series.copy()
    out[flagged] = np.nan
    return out, flagged

df["UFP"], flagged = blank_repeated_blocks(df["UFP"])
print("UFP values set to missing (copied blocks):", flagged.sum())
print(df.index[flagged].floor("D").unique().strftime("%d %b").tolist())

# Check the NOx relation
coef = np.linalg.lstsq(df[["NO2", "NO"]].values, df["NOx"].values, rcond=None)[0]
print("\nNOx ≈ %.2f·NO2 + %.2f·NO" % tuple(coef))

# %% [markdown]
# ### 1.3 Missing values

# %%
missing = df[[TARGET] + FEATURES].isna().sum()
print("Missing values per column:")
print(missing[missing > 0])

# Common strategy (do not change, so results are comparable):
#  - drop rows where the target is missing
#  - fill short gaps (up to 3 time steps) in the features by linear interpolation in time
#  - drop the remaining rows with missing features
df = df.dropna(subset=[TARGET])
df[FEATURES] = df[FEATURES].interpolate(method="time", limit=3)
df = df.dropna(subset=FEATURES)
print("Rows after cleaning:", len(df))

# Continuous segments (no gap > 1 hour): useful for lagged features and sequence models
df["segment"] = (df.index.to_series().diff() != pd.Timedelta("1h")).cumsum()
print("Number of continuous segments:", df["segment"].nunique())

# %% [markdown]
# ## 2. Exploration (Part 0.1)
#
# Complete the plots below and **write your interpretation** in a markdown cell under each one.

# %%
# Distribution of BC and log(BC)
fig, ax = plt.subplots(1, 2)
df[TARGET].hist(bins=100, ax=ax[0]); ax[0].set_title("BC")
np.log(df[TARGET].clip(lower=1e-3)).hist(bins=100, ax=ax[1]); ax[1].set_title("log(BC)")
plt.tight_layout(); plt.show()

# %%
# Correlation matrix
corr = df[[TARGET] + FEATURES].corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
fig.colorbar(im); plt.tight_layout(); plt.show()

# %%
# TODO: mean BC by hour of day and by day of week
# Hint: df.groupby(df.index.hour)[TARGET].mean().plot()

# %% [markdown]
# ## 3. Time features and chronological split (Part 0.2, 0.3) — do not change
#
# `USE_LOG_TARGET` is the only setting you may change here. Justify your choice in the report.

# %%
USE_LOG_TARGET = True   # model log(BC) instead of BC?

def add_time_features(d):
    d = d.copy()
    hour = d.index.hour + d.index.minute / 60
    dow = d.index.dayofweek
    d["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    d["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    d["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return d

df = add_time_features(df)
TIME_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
ALL_FEATURES = FEATURES + TIME_FEATURES

# Chronological split: 70% train, 15% validation, 15% test
n = len(df)
i_train, i_val = int(0.70 * n), int(0.85 * n)
train, val, test = df.iloc[:i_train], df.iloc[i_train:i_val], df.iloc[i_val:]
print("Train:", train.index.min(), "->", train.index.max(), len(train))
print("Val:  ", val.index.min(), "->", val.index.max(), len(val))
print("Test: ", test.index.min(), "->", test.index.max(), len(test))
# Note: the data covers Jan–mid-April and late July–early November 2019.
# Training therefore contains winter, spring and summer; validation and test are autumn.

def target(d):
    y = d[TARGET].values
    return np.log(np.clip(y, 1e-3, None)) if USE_LOG_TARGET else y

def to_bc(y):
    # Back-transform predictions to BC units
    return np.exp(y) if USE_LOG_TARGET else y

X_train, X_val, X_test = train[ALL_FEATURES].values, val[ALL_FEATURES].values, test[ALL_FEATURES].values
y_train, y_val, y_test = target(train), target(val), target(test)

# Standardisation: fitted on TRAINING data only
scaler = StandardScaler().fit(X_train)
Xs_train, Xs_val, Xs_test = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

# Cross-validation splitter for hyperparameter tuning on the training set
tscv = TimeSeriesSplit(n_splits=5)

# %% [markdown]
# ## 4. Metrics and results table
#
# All metrics are computed **in BC units** (after back-transforming), so models with and without the log target are comparable. Call `evaluate(...)` for every model you want in your final table.

# %%
RESULTS = []

def evaluate(name, y_true_t, y_pred_t, split="val", train_time=None, notes=""):
    # y_true_t, y_pred_t: in the (possibly log) target space used for training
    yt, yp = to_bc(np.asarray(y_true_t)), to_bc(np.asarray(y_pred_t))
    row = dict(model=name, split=split,
               RMSE=np.sqrt(mean_squared_error(yt, yp)),
               MAE=mean_absolute_error(yt, yp),
               R2=r2_score(yt, yp),
               train_time_s=train_time, notes=notes)
    RESULTS.append(row)
    return row

def results_table():
    return pd.DataFrame(RESULTS).round(4)

# %% [markdown]
# ## 5. Baselines (Part 0.4)

# %%
# Baseline 1: training mean
pred = np.full_like(y_val, y_train.mean())
evaluate("Baseline: train mean", y_val, pred)

# Baseline 2: mean per hour of day
hourly_mean = pd.Series(y_train, index=train.index.hour).groupby(level=0).mean()
pred = hourly_mean.reindex(val.index.hour).fillna(y_train.mean()).values
evaluate("Baseline: hour-of-day mean", y_val, pred)

# Plain linear regression, as a reference
t0 = time.time(); lr = LinearRegression().fit(Xs_train, y_train); t = time.time() - t0
evaluate("Linear regression (sklearn)", y_val, lr.predict(Xs_val), train_time=t)

print(results_table())

# %% [markdown]
# ### 5.1 To shuffle or not to shuffle? (Part 0.3 experiment)
#
# In most textbook datasets the rows are independent, so shuffling before splitting is harmless. **Here it is not**: consecutive hours are almost identical (autocorrelation), and the relation between BC and the other variables changes with the **season** (traffic, heating, meteorology).
#
# `compare_protocols` evaluates the **same model** under six protocols, from "most shuffled" to "most realistic". It uses only the development data (training + validation); the test set is not touched.
#
# | Protocol | What is held out | Leaks neighbouring hours? | Tests a new season? |
# |---|---|---|---|
# | 1. Shuffled K-fold | random hours | yes | no |
# | 2. Blocked by week | whole weeks, spread over the year | almost not | no |
# | 3. Contiguous K-fold | ~1.5-month blocks (uses future to predict past) | no | partly |
# | 4. Forward chaining | the next block, training only on the past | no | partly |
# | 5–6. Season swap | train on one half of the year, test on the other | no | yes |

# %%
from sklearn.model_selection import KFold, GroupKFold
from sklearn.base import clone
from sklearn.pipeline import make_pipeline

def compare_protocols(model, X, y, index, n_splits=5, seed=SEED):
    # Evaluate the SAME model under different validation protocols (metrics in BC units).
    # X, y: development data (training + validation, never the test set), in time order.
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

dev = pd.concat([train, val])                 # development data, in time order
X_dev, y_dev = dev[ALL_FEATURES].values, target(dev)

# The scaler is inside the pipeline, so it is re-fitted on each training fold (no leakage)
lin = make_pipeline(StandardScaler(), LinearRegression())
protocols_lin = compare_protocols(lin, X_dev, y_dev, dev.index)
print(protocols_lin)

# %%
# TODO: run compare_protocols with a more flexible model, e.g.
#   from sklearn.ensemble import RandomForestRegressor
#   rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
#   protocols_rf = compare_protocols(rf, X_dev, y_dev, dev.index)
# and plot R2 per protocol for both models (e.g. a horizontal bar chart).
#
# Questions for your report:
#  - Which protocol would you report to someone who wants to use the proxy next month? Why?
#  - How much of the drop is due to neighbouring hours (1 vs 2) and how much to a change of season (2 vs 5-6)?
#  - Does the linear model or the flexible model suffer more when tested on the other season? Why?
#    (Hint: what does each model do outside the range of its training data, and what does exp() do to that?)

# %% [markdown]
# ---
# # Module A: Linear models

# %%
# A1. Normal equations (write them yourself with NumPy)
def add_intercept(X):
    return np.column_stack([np.ones(len(X)), X])

XA = add_intercept(Xs_train)
# TODO: compute the condition number of XA.T @ XA  (np.linalg.cond)
# TODO: solve beta = (X^T X)^{-1} X^T y   (try np.linalg.solve, then np.linalg.pinv)
# TODO: repeat after removing "NOx" from the features and compare

# %%
# A2-A4. Mini-batch gradient descent (write it yourself, no sklearn)
def gradient_descent(X, y, lr=0.01, batch_size=None, epochs=50, seed=SEED):
    # X must already include the intercept column.
    # batch_size=None -> full batch; 1 -> SGD.
    # Returns the final coefficients and the training MSE after each epoch.
    r = np.random.default_rng(seed)
    n, p = X.shape
    beta = np.zeros(p)
    bs = n if batch_size is None else batch_size
    history = []
    for epoch in range(epochs):
        idx = r.permutation(n)
        for start in range(0, n, bs):
            b = idx[start:start + bs]
            # TODO: gradient of the MSE on the batch, and the update of beta
            grad = np.zeros(p)          # <-- replace
            beta = beta - lr * grad
        history.append(np.mean((X @ beta - y) ** 2))
    return beta, history

# Example of use (after completing the TODO):
# beta_full, h_full = gradient_descent(XA, y_train, lr=0.1, batch_size=None, epochs=100)
# beta_mb,   h_mb   = gradient_descent(XA, y_train, lr=0.01, batch_size=32,  epochs=20)
# plt.plot(h_full, label="full batch"); plt.plot(h_mb, label="batch 32"); plt.yscale("log"); plt.legend()
# For A3, call it with add_intercept(X_train) (unscaled) instead of XA.

# %%
# A5. Forward selection vs. LASSO vs. ridge
from sklearn.linear_model import LassoCV, RidgeCV, lasso_path
from sklearn.feature_selection import SequentialFeatureSelector

# TODO: SequentialFeatureSelector(LinearRegression(), direction="forward", cv=tscv, n_features_to_select=k)
# TODO: LassoCV(cv=tscv), RidgeCV(alphas=np.logspace(-3, 3, 50), cv=tscv)
# TODO: plot coefficient paths (lasso_path, and a loop over alphas for ridge); label the NO/NO2/NOx lines

# %% [markdown]
# ---
# # Module B: Kernel methods
#
# Kernel methods scale as O(n³), so work with a random subsample of the **training** set.

# %%
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.svm import SVR

N_SUB = 2000
sub = rng.choice(len(Xs_train), size=min(N_SUB, len(Xs_train)), replace=False)
Xk, yk = Xs_train[sub], y_train[sub]
yk_mean = yk.mean()   # centre the target: the GP prior mean is 0

# B1. TODO: fit KernelRidge(kernel="rbf", gamma=1/(2*l**2), alpha=lam) on (Xk, yk - yk_mean)
#           and GaussianProcessRegressor(kernel=RBF(l), alpha=lam, optimizer=None) on the same data.
#           Compare the predictions on Xs_val (np.max(np.abs(diff))).
# B2. TODO: vary the length scale; plot predictions for a two-week window of the validation set
# B3. TODO: gp.predict(Xs_val, return_std=True) -> 95% interval coverage
# B4. TODO: ARD kernel: ConstantKernel() * RBF(length_scale=np.ones(Xk.shape[1])) + WhiteKernel()
# B5. TODO: SVR(epsilon=..., C=...); number of support vectors = len(svr.support_)

# %% [markdown]
# ---
# # Module C: Ensembles

# %%
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

# Trees do not need scaled inputs: X_train / X_val can be used directly.
# C1. TODO: DecisionTreeRegressor() vs BaggingRegressor(DecisionTreeRegressor(), n_estimators=100)
#           vs RandomForestRegressor(n_estimators=100, max_features=...)
# C2. TODO: validation error vs n_estimators and vs max_features
# C3. TODO: RandomForestRegressor(oob_score=True) -> compare rf.oob_score_ with R2 on the validation set
# C4. TODO: rf.feature_importances_ vs permutation_importance(rf, X_val, y_val, n_repeats=10)
# C5. TODO: HistGradientBoostingRegressor(learning_rate=..., max_depth=3, max_iter=2000,
#           early_stopping=True, validation_fraction=0.15)  # note: its internal split is random!
#           Alternative: GradientBoostingRegressor + staged_predict(X_val) to plot error vs number of trees.

# %% [markdown]
# ---
# # Module D: Neural networks
#
# The skeleton below uses **PyTorch** (`pip install torch`). You may use Keras instead if you prefer.

# %%
def make_windows(X, y, segments, window):
    # Build sequences of the past `window` hours to predict y at the last hour.
    # Windows that cross a gap in the data (a change of segment) are skipped.
    # Returns X_seq (n_windows, window, n_features), the matching y, and the row index of each target.
    idx = [i for i in range(window - 1, len(X))
           if segments[i - window + 1] == segments[i]]
    X_seq = np.stack([X[i - window + 1:i + 1] for i in idx])
    return X_seq.astype(np.float32), y[idx].astype(np.float32), np.array(idx)

# Example: past 12 hours
# Xw_train, yw_train, iw_train = make_windows(Xs_train, y_train, train["segment"].values, 12)
# For the "flat" FFNN in D4: Xw_train.reshape(len(Xw_train), -1)

# %%
try:
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)

    def train_torch(model, Xtr, ytr, Xva, yva, epochs=100, lr=1e-3, batch_size=256,
                    weight_decay=0.0, patience=None):
        # Trains with Adam and MSE; returns training and validation loss per epoch.
        # patience=None -> no early stopping; otherwise stop after `patience` epochs without improvement
        # and restore the best weights.
        Xtr, ytr = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32).view(-1, 1)
        Xva, yva = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32).view(-1, 1)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.MSELoss()
        hist_tr, hist_va, best, best_state, wait = [], [], np.inf, None, 0
        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(len(Xtr))
            for s in range(0, len(Xtr), batch_size):
                b = perm[s:s + batch_size]
                opt.zero_grad()
                loss = loss_fn(model(Xtr[b]), ytr[b])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                hist_tr.append(loss_fn(model(Xtr), ytr).item())
                hist_va.append(loss_fn(model(Xva), yva).item())
            if patience is not None:
                if hist_va[-1] < best:
                    best, wait = hist_va[-1], 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    wait += 1
                    if wait >= patience:
                        break
        if best_state is not None:
            model.load_state_dict(best_state)
        return hist_tr, hist_va

    def predict_torch(model, X):
        model.eval()
        with torch.no_grad():
            return model(torch.tensor(X, dtype=torch.float32)).numpy().ravel()

    p = Xs_train.shape[1]
    # D1. No hidden layer = linear regression
    linear_net = nn.Linear(p, 1)
    # D2. TODO: nn.Sequential(nn.Linear(p, 32), nn.ReLU(), nn.Linear(32, 1)), then two hidden layers
    # D3. TODO: weight_decay=1e-3 in train_torch; nn.Dropout(0.2) between layers
    # D4. TODO (optional): nn.LSTM(input_size=p, hidden_size=32, batch_first=True) + nn.Linear(32, 1)
    #     (use the output of the last time step), or nn.Conv1d on the windows from make_windows
except ImportError:
    print("PyTorch is not installed: run `pip install torch` if you chose Module D.")

# %% [markdown]
# ---
# # Part E: Synthesis
#
# Only when all models are final: evaluate your best model of each module **once** on the test set.

# %%
# TODO: for each final model m (refit on train, or on train + val if you prefer, and say so):
# evaluate("<name>", y_test, m.predict(Xs_test), split="test", train_time=...)

final = results_table()
print(final[final.split == "test"] if (final.split == "test").any() else final)

# %%
# E3. Residuals by hour of day for your best model (replace `best_pred_test`)
# res = to_bc(y_test) - to_bc(best_pred_test)
# pd.Series(res, index=test.index.hour).groupby(level=0).agg(["mean", "std"]).plot()
