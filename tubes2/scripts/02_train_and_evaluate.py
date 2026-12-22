"""Step 2-4 (Tubes 2): Feature Engineering (Scenario A & B), Chronological Split,
Multi-Family Model Training (Ridge, LightGBM, XGBoost GPU, PyTorch Entity-Embedding MLP),
Ablation Proofs (Target Transform & Holiday Feature), SHAP Interpretability, and Error Analysis.

All preprocessing statistics (StandardScaler, lag imputation medians) are fit STRICTLY on Train.
"""
import functools
import json
import math
import time
from pathlib import Path

print = functools.partial(print, flush=True)

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = Path("/content/tubes2")
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["axes.axisbelow"] = True

# Official 2026 U.S. Federal Holidays (OPM) within Jan 1 - Dec 10, 2026
US_HOLIDAYS_2026 = {
    "2026-01-01",  # New Year's Day
    "2026-01-19",  # Martin Luther King Jr. Day
    "2026-02-16",  # Washington's Birthday
    "2026-05-25",  # Memorial Day
    "2026-06-19",  # Juneteenth
    "2026-07-03",  # Independence Day (observed)
    "2026-07-04",  # Independence Day (actual)
    "2026-09-07",  # Labor Day
    "2026-10-12",  # Columbus Day (in Validation)
    "2026-11-11",  # Veterans Day (in Test)
    "2026-11-26",  # Thanksgiving Day (in Test)
}

TRAIN_START = pd.Timestamp("2026-01-08 00:00")
VAL_START   = pd.Timestamp("2026-10-01 00:00")
TEST_START  = pd.Timestamp("2026-11-01 00:00")


def eval_metrics(y_true_raw: np.ndarray, y_pred_log: np.ndarray) -> dict:
    """Compute dual-scale metrics: log-scale (RMSLE, R2_log) and original rider scale (MAE, RMSE, WAPE, SMAPE, R2_raw)."""
    y_true_raw = np.asarray(y_true_raw, dtype=np.float64)
    y_true_log = np.log1p(y_true_raw)
    # Clip log predictions to sensible non-negative range before expm1
    y_pred_log = np.clip(np.asarray(y_pred_log, dtype=np.float64), 0.0, 12.0)
    y_pred_raw = np.expm1(y_pred_log)

    rmsle = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    r2_log = float(r2_score(y_true_log, y_pred_log))
    mae = float(mean_absolute_error(y_true_raw, y_pred_raw))
    rmse = float(np.sqrt(mean_squared_error(y_true_raw, y_pred_raw)))
    r2_raw = float(r2_score(y_true_raw, y_pred_raw))
    wape = float(np.sum(np.abs(y_true_raw - y_pred_raw)) / np.sum(y_true_raw) * 100.0)
    smape = float(np.mean(2.0 * np.abs(y_true_raw - y_pred_raw) / (np.abs(y_true_raw) + np.abs(y_pred_raw) + 1e-8)) * 100.0)
    return {
        "rmsle": round(rmsle, 5),
        "r2_log": round(r2_log, 5),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "wape_pct": round(wape, 2),
        "smape_pct": round(smape, 2),
        "r2_raw": round(r2_raw, 5),
    }


def eval_metrics_from_raw(y_true_raw: np.ndarray, y_pred_raw: np.ndarray) -> dict:
    y_pred_raw = np.clip(np.asarray(y_pred_raw, dtype=np.float64), 0.0, None)
    return eval_metrics(y_true_raw, np.log1p(y_pred_raw))


print(f"=== LOADING PARQUET ON {DEVICE} ===")
t_all = time.time()
df = pd.read_parquet(ROOT / "mta_station_hour_2026_1218.parquet")
stations_lu = pd.read_parquet(ROOT / "stations_lookup.parquet")
df = df.merge(
    stations_lu[["station_complex_id", "station_complex", "latitude", "longitude"]],
    on="station_complex_id",
    how="left",
)

# Consistent categorical ordering
station_cats = sorted(df["station_complex_id"].astype(str).unique())
borough_cats = sorted(df["borough"].astype(str).unique())
df["station_complex_id"] = pd.Categorical(df["station_complex_id"].astype(str), categories=station_cats)
df["borough"] = pd.Categorical(df["borough"].astype(str), categories=borough_cats)
df["station_code"] = df["station_complex_id"].cat.codes.astype("int32")
df["borough_code"] = df["borough"].cat.codes.astype("int8")

# Base calendar & cyclical features (Scenario A)
ts = df["transit_timestamp"]
df["date"] = ts.dt.normalize()
df["hour"] = ts.dt.hour.astype("int8")
df["day_of_week"] = ts.dt.dayofweek.astype("int8")
df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
df["month"] = ts.dt.month.astype("int8")
df["is_us_holiday"] = ts.dt.strftime("%Y-%m-%d").isin(US_HOLIDAYS_2026).astype("int8")
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0).astype("float32")
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0).astype("float32")
df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0).astype("float32")
df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0).astype("float32")
df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12.0).astype("float32")
df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12.0).astype("float32")
df["latitude"] = df["latitude"].astype("float32")
df["longitude"] = df["longitude"].astype("float32")

print(f"Base rows loaded: {len(df):,} | Computing strictly causal lag features (Scenario B)...")
t_lag = time.time()

# Build strictly causal lag features on exact calendar day grid per (station_code, hour)
# Using integer day_idx guarantees exact 1-day (24h) and 7-day (168h) calendar spacing even across absent station-hours!
day_origin = pd.Timestamp("2026-01-01")
df["day_idx"] = (df["date"] - day_origin).dt.days.astype("int16")
n_days = int(df["day_idx"].max()) + 1
n_st = len(station_cats)

# Dense 3D tensor (n_st, 24, n_days) initialized to NaN -> O(1) vectorized exact lag lookups in <1 second!
grid = np.full((n_st, 24, n_days), np.nan, dtype=np.float32)
grid[df["station_code"].values, df["hour"].values, df["day_idx"].values] = df["log_ridership"].values

# Exact lag_24h (day_idx - 1) and lag_168h (day_idx - 7)
lag24_grid = np.full_like(grid, np.nan)
lag24_grid[:, :, 1:] = grid[:, :, :-1]

lag168_grid = np.full_like(grid, np.nan)
lag168_grid[:, :, 7:] = grid[:, :, :-7]

# Exact causal rolling mean over past 7 days (d-7 .. d-1) at same (station, hour)
# Compute via cumulative sum & count of valid observations -> vectorized, zero loops over stations!
valid = (~np.isnan(grid)).astype(np.int32)
filled0 = np.where(np.isnan(grid), 0.0, grid).astype(np.float64)
csum = np.concatenate([np.zeros((n_st, 24, 1)), np.cumsum(filled0, axis=2)], axis=2)
ccnt = np.concatenate([np.zeros((n_st, 24, 1), dtype=np.int32), np.cumsum(valid, axis=2)], axis=2)

roll7_grid = np.full_like(grid, np.nan)
for d in range(1, n_days):
    lo = max(0, d - 7)
    s_val = csum[:, :, d] - csum[:, :, lo]
    c_val = ccnt[:, :, d] - ccnt[:, :, lo]
    roll7_grid[:, :, d] = np.where(c_val > 0, s_val / np.maximum(c_val, 1), np.nan)

# Exact causal rolling mean over past 4 occurrences of exact same weekday & hour (d-7, d-14, d-21, d-28)
roll4w_grid = np.full_like(grid, np.nan)
for d in range(7, n_days):
    idxs = [d - 7 * k for k in (1, 2, 3, 4) if d - 7 * k >= 0]
    sub = grid[:, :, idxs]
    cnt = np.sum(~np.isnan(sub), axis=2)
    sm = np.nansum(sub, axis=2)
    roll4w_grid[:, :, d] = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)

st_i, hr_i, dy_i = df["station_code"].values, df["hour"].values, df["day_idx"].values
df["lag_24h"] = lag24_grid[st_i, hr_i, dy_i]
df["lag_168h"] = lag168_grid[st_i, hr_i, dy_i]
df["roll_7d_same_hour"] = roll7_grid[st_i, hr_i, dy_i]
df["roll_4w_same_dow_hour"] = roll4w_grid[st_i, hr_i, dy_i]
df["lag_24h_missing"] = df["lag_24h"].isna().astype("int8")
df["lag_168h_missing"] = df["lag_168h"].isna().astype("int8")
del grid, lag24_grid, lag168_grid, roll7_grid, roll4w_grid, csum, ccnt, valid, filled0
print(f"Causal lag features built in {time.time() - t_lag:.1f}s")

# Drop warmup week (Jan 1-7) uniformly across BOTH Scenario A & Scenario B so splits are 100% identical!
df_mod = df.loc[df["transit_timestamp"] >= TRAIN_START].reset_index(drop=True)
train_mask = df_mod["transit_timestamp"] < VAL_START
val_mask = (df_mod["transit_timestamp"] >= VAL_START) & (df_mod["transit_timestamp"] < TEST_START)
test_mask = df_mod["transit_timestamp"] >= TEST_START

# Train-only median imputation for rare missing lags (~1.3% absent station-hours)
train_st_hr_med = df_mod.loc[train_mask].groupby(["station_code", "hour"])["log_ridership"].median()
train_global_med = float(df_mod.loc[train_mask, "log_ridership"].median())
fallback_med = df_mod.set_index(["station_code", "hour"]).index.map(train_st_hr_med).fillna(train_global_med).values.astype("float32")

for col in ["lag_24h", "lag_168h", "roll_7d_same_hour", "roll_4w_same_dow_hour"]:
    miss = df_mod[col].isna()
    df_mod.loc[miss, col] = fallback_med[miss.values]

assert df_mod[["lag_24h", "lag_168h", "roll_7d_same_hour", "roll_4w_same_dow_hour"]].isna().sum().sum() == 0

split_info = {
    "warmup_dropped_rows": int(len(df) - len(df_mod)),
    "train_rows": int(train_mask.sum()),
    "val_rows": int(val_mask.sum()),
    "test_rows": int(test_mask.sum()),
    "train_range": [str(df_mod.loc[train_mask, "transit_timestamp"].min()), str(df_mod.loc[train_mask, "transit_timestamp"].max())],
    "val_range": [str(df_mod.loc[val_mask, "transit_timestamp"].min()), str(df_mod.loc[val_mask, "transit_timestamp"].max())],
    "test_range": [str(df_mod.loc[test_mask, "transit_timestamp"].min()), str(df_mod.loc[test_mask, "transit_timestamp"].max())],
    "lag_24h_missing_pct": round(float(df_mod["lag_24h_missing"].mean() * 100), 2),
    "lag_168h_missing_pct": round(float(df_mod["lag_168h_missing"].mean() * 100), 2),
}
print("Split summary:", json.dumps(split_info, indent=2))

# Feature definitions
CAT_COLS = ["station_complex_id", "borough"]
NUM_A = ["hour", "day_of_week", "is_weekend", "month", "is_us_holiday",
         "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
         "latitude", "longitude"]
LAG_COLS = ["lag_24h", "lag_168h", "roll_7d_same_hour", "roll_4w_same_dow_hour",
            "lag_24h_missing", "lag_168h_missing"]

FEATS_A = CAT_COLS + NUM_A
FEATS_B = CAT_COLS + NUM_A + LAG_COLS

# Prepare split views
tr_df = df_mod.loc[train_mask].reset_index(drop=True)
va_df = df_mod.loc[val_mask].reset_index(drop=True)
te_df = df_mod.loc[test_mask].reset_index(drop=True)

y_tr_log = tr_df["log_ridership"].values.astype(np.float32)
y_va_log = va_df["log_ridership"].values.astype(np.float32)
y_te_log = te_df["log_ridership"].values.astype(np.float32)

y_tr_raw = tr_df["ridership"].values.astype(np.float64)
y_va_raw = va_df["ridership"].values.astype(np.float64)
y_te_raw = te_df["ridership"].values.astype(np.float64)

results = {
    "device": str(DEVICE),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "split": split_info,
    "baselines": {
        "seasonal_naive_168h": {
            "val": eval_metrics(y_va_raw, va_df["lag_168h"].values),
            "test": eval_metrics(y_te_raw, te_df["lag_168h"].values),
        },
        "station_hour_median": {
            "val": eval_metrics(y_va_raw, fallback_med[val_mask.values]),
            "test": eval_metrics(y_te_raw, fallback_med[test_mask.values]),
        },
    },
    "scenarios": {"A": {}, "B": {}},
    "tuning": {},
    "ablations": {},
}
print("Baselines (Test) -> Seasonal Naive 168h:", results["baselines"]["seasonal_naive_168h"]["test"])
print("Baselines (Test) -> Station-Hour Median:", results["baselines"]["station_hour_median"]["test"])
test_preds = {}  # (scenario, model_name) -> np.ndarray of log predictions


# ==============================================================================
# MODEL 1: RIDGE REGRESSION (Linear Baseline, One-Hot + StandardScaler)
# ==============================================================================
def run_ridge(scenario_key: str, include_lags: bool):
    print(f"\n--- [Scenario {scenario_key}] Ridge Regression ---")
    t0 = time.time()
    # Do NOT one-hot encode `month`: under a chronological split (Train Jan-Sep, Val Oct, Test Nov-Dec),
    # future months are out-of-vocabulary for discrete indicators; smooth month_sin/month_cos extrapolate cleanly.
    ohe_cols = ["station_complex_id", "borough", "hour", "day_of_week"]
    ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    X_tr_cat = ohe.fit_transform(tr_df[ohe_cols])
    X_va_cat = ohe.transform(va_df[ohe_cols])
    X_te_cat = ohe.transform(te_df[ohe_cols])

    cont_cols = ["is_weekend", "is_us_holiday", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "latitude", "longitude"]
    if include_lags:
        cont_cols = cont_cols + LAG_COLS

    scaler = StandardScaler()
    X_tr_num = sp.csr_matrix(scaler.fit_transform(tr_df[cont_cols].values.astype(np.float32)))
    X_va_num = sp.csr_matrix(scaler.transform(va_df[cont_cols].values.astype(np.float32)))
    X_te_num = sp.csr_matrix(scaler.transform(te_df[cont_cols].values.astype(np.float32)))

    X_tr = sp.hstack([X_tr_cat, X_tr_num], format="csr")
    X_va = sp.hstack([X_va_cat, X_va_num], format="csr")
    X_te = sp.hstack([X_te_cat, X_te_num], format="csr")

    tuning_log = []
    best_alpha, best_val_rmsle, best_model = None, 1e9, None
    for alpha in [0.1, 1.0, 10.0, 50.0, 100.0]:
        ts_a = time.time()
        m = Ridge(alpha=alpha, solver="lsqr", max_iter=500, random_state=SEED)
        m.fit(X_tr, y_tr_log)
        p_va = m.predict(X_va)
        vm = eval_metrics(y_va_raw, p_va)
        tuning_log.append({"alpha": alpha, "val_rmsle": vm["rmsle"], "val_mae": vm["mae"], "time_sec": round(time.time() - ts_a, 2)})
        if vm["rmsle"] < best_val_rmsle:
            best_val_rmsle = vm["rmsle"]
            best_alpha = alpha
            best_model = m

    t_fit_best = time.time()
    best_model = Ridge(alpha=best_alpha, solver="lsqr", max_iter=500, random_state=SEED)
    best_model.fit(X_tr, y_tr_log)
    train_sec = round(time.time() - t_fit_best, 2)

    t_inf = time.time()
    p_va = best_model.predict(X_va)
    p_te = best_model.predict(X_te)
    inf_sec = round(time.time() - t_inf, 3)

    res = {
        "best_params": {"alpha": best_alpha, "n_features_encoded": int(X_tr.shape[1])},
        "train_time_sec": train_sec,
        "infer_time_sec": inf_sec,
        "val": eval_metrics(y_va_raw, p_va),
        "test": eval_metrics(y_te_raw, p_te),
    }
    results["scenarios"][scenario_key]["Ridge"] = res
    results["tuning"][f"Ridge_{scenario_key}"] = tuning_log
    test_preds[(scenario_key, "Ridge")] = p_te.astype(np.float32)
    print(f"Ridge [{scenario_key}] best alpha={best_alpha} | Val RMSLE={res['val']['rmsle']:.4f} | Test RMSLE={res['test']['rmsle']:.4f}, MAE={res['test']['mae']:.1f}, WAPE={res['test']['wape_pct']:.2f}% ({train_sec}s)")


# ==============================================================================
# MODEL 2: LIGHTGBM (Leaf-wise GBDT, Native Categorical)
# ==============================================================================
def run_lgbm(scenario_key: str, feats: list):
    print(f"\n--- [Scenario {scenario_key}] LightGBM ---")
    X_tr, X_va, X_te = tr_df[feats], va_df[feats], te_df[feats]
    grid_cfgs = [
        {"num_leaves": 63,  "min_child_samples": 80,  "colsample_bytree": 0.90, "subsample": 0.8},
        {"num_leaves": 127, "min_child_samples": 80,  "colsample_bytree": 0.85, "subsample": 0.8},
        {"num_leaves": 255, "min_child_samples": 120, "colsample_bytree": 0.80, "subsample": 0.8},
    ]
    tuning_log = []
    best_cfg, best_val_rmsle, best_model, best_train_sec = None, 1e9, None, 0.0
    for cfg in grid_cfgs:
        t0 = time.time()
        m = lgb.LGBMRegressor(
            objective="regression",
            learning_rate=0.10,
            n_estimators=1000,
            max_bin=127,
            subsample_freq=1,
            reg_lambda=1.0,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
            **cfg,
        )
        m.fit(
            X_tr, y_tr_log,
            eval_set=[(X_va, y_va_log)],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        dt = round(time.time() - t0, 2)
        p_va = m.predict(X_va)
        vm = eval_metrics(y_va_raw, p_va)
        tuning_log.append({**cfg, "best_iteration": int(m.best_iteration_), "val_rmsle": vm["rmsle"], "val_mae": vm["mae"], "time_sec": dt})
        print(f"  LGBM cfg leaves={cfg['num_leaves']} mcs={cfg['min_child_samples']} -> iter={m.best_iteration_}, val_rmsle={vm['rmsle']:.5f}, val_mae={vm['mae']:.1f} ({dt}s)")
        if vm["rmsle"] < best_val_rmsle:
            best_val_rmsle = vm["rmsle"]
            best_cfg = {**cfg, "best_iteration": int(m.best_iteration_)}
            best_model = m
            best_train_sec = dt

    p_va = best_model.predict(X_va)
    t_inf = time.time()
    p_te = best_model.predict(X_te)
    inf_sec = round(time.time() - t_inf, 3)

    imp = pd.Series(best_model.booster_.feature_importance(importance_type="gain"), index=feats).sort_values(ascending=False)
    imp_pct = (imp / imp.sum() * 100.0).round(2).to_dict()

    res = {
        "best_params": best_cfg,
        "train_time_sec": best_train_sec,
        "infer_time_sec": inf_sec,
        "val": eval_metrics(y_va_raw, p_va),
        "test": eval_metrics(y_te_raw, p_te),
        "feature_importance_gain_pct": imp_pct,
    }
    results["scenarios"][scenario_key]["LightGBM"] = res
    results["tuning"][f"LightGBM_{scenario_key}"] = tuning_log
    test_preds[(scenario_key, "LightGBM")] = p_te.astype(np.float32)
    print(f"LightGBM [{scenario_key}] BEST | Val RMSLE={res['val']['rmsle']:.4f} | Test RMSLE={res['test']['rmsle']:.4f}, MAE={res['test']['mae']:.1f}, WAPE={res['test']['wape_pct']:.2f}%")
    return best_model


# ==============================================================================
# MODEL 3: XGBOOST (Depth-wise GPU hist, Native Categorical)
# ==============================================================================
def run_xgb(scenario_key: str, feats: list):
    print(f"\n--- [Scenario {scenario_key}] XGBoost (GPU hist) ---")
    X_tr, X_va, X_te = tr_df[feats], va_df[feats], te_df[feats]
    grid_cfgs = [
        {"max_depth": 6,  "min_child_weight": 30, "colsample_bytree": 0.85, "subsample": 0.8},
        {"max_depth": 8,  "min_child_weight": 50, "colsample_bytree": 0.85, "subsample": 0.8},
        {"max_depth": 10, "min_child_weight": 80, "colsample_bytree": 0.80, "subsample": 0.8},
    ]
    tuning_log = []
    best_cfg, best_val_rmsle, best_model, best_train_sec = None, 1e9, None, 0.0
    for cfg in grid_cfgs:
        t0 = time.time()
        m = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            enable_categorical=True,
            max_cat_to_onehot=8,
            learning_rate=0.08,
            n_estimators=1200,
            reg_lambda=1.5,
            early_stopping_rounds=40,
            random_state=SEED,
            **cfg,
        )
        m.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], verbose=False)
        dt = round(time.time() - t0, 2)
        p_va = m.predict(X_va)
        vm = eval_metrics(y_va_raw, p_va)
        best_it = int(m.best_iteration)
        tuning_log.append({**cfg, "best_iteration": best_it, "val_rmsle": vm["rmsle"], "val_mae": vm["mae"], "time_sec": dt})
        print(f"  XGB cfg depth={cfg['max_depth']} mcw={cfg['min_child_weight']} -> iter={best_it}, val_rmsle={vm['rmsle']:.5f}, val_mae={vm['mae']:.1f} ({dt}s)")
        if vm["rmsle"] < best_val_rmsle:
            best_val_rmsle = vm["rmsle"]
            best_cfg = {**cfg, "best_iteration": best_it}
            best_model = m
            best_train_sec = dt

    p_va = best_model.predict(X_va)
    t_inf = time.time()
    p_te = best_model.predict(X_te)
    inf_sec = round(time.time() - t_inf, 3)

    res = {
        "best_params": best_cfg,
        "train_time_sec": best_train_sec,
        "infer_time_sec": inf_sec,
        "val": eval_metrics(y_va_raw, p_va),
        "test": eval_metrics(y_te_raw, p_te),
    }
    results["scenarios"][scenario_key]["XGBoost"] = res
    results["tuning"][f"XGBoost_{scenario_key}"] = tuning_log
    test_preds[(scenario_key, "XGBoost")] = p_te.astype(np.float32)
    print(f"XGBoost [{scenario_key}] BEST | Val RMSLE={res['val']['rmsle']:.4f} | Test RMSLE={res['test']['rmsle']:.4f}, MAE={res['test']['mae']:.1f}, WAPE={res['test']['wape_pct']:.2f}%")
    return best_model


# ==============================================================================
# MODEL 4: PYTORCH TABULAR RESNET-MLP + ENTITY EMBEDDINGS (GPU Deep Learning)
# ==============================================================================
class EntityEmbeddingMLP(nn.Module):
    def __init__(self, n_stations: int, n_boroughs: int, n_num: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        # Embed only categorical domains 100% observed during Train (Jan-Sep).
        # `month` is intentionally excluded from discrete embeddings because Oct-Dec never appear in Train;
        # annual seasonality is instead supplied via continuous cyclical month_sin and month_cos.
        self.emb_st = nn.Embedding(n_stations, 16)
        self.emb_hr = nn.Embedding(24, 6)
        self.emb_dow = nn.Embedding(7, 3)
        self.emb_bo = nn.Embedding(n_boroughs, 3)
        in_dim = 16 + 6 + 3 + 3 + n_num
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        # Two residual blocks
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_cat, x_num):
        e = torch.cat([
            self.emb_st(x_cat[:, 0]),
            self.emb_hr(x_cat[:, 1]),
            self.emb_dow(x_cat[:, 2]),
            self.emb_bo(x_cat[:, 3]),
            x_num,
        ], dim=1)
        h = self.in_proj(e)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head(h).squeeze(-1)


def run_pytorch_mlp(scenario_key: str, include_lags: bool):
    print(f"\n--- [Scenario {scenario_key}] PyTorch Entity-Embedding MLP (GPU) ---")
    num_cols = ["is_weekend", "is_us_holiday", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "latitude", "longitude"]
    if include_lags:
        num_cols = num_cols + LAG_COLS

    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(tr_df[num_cols].values.astype(np.float32)).astype(np.float32)
    X_va_num = scaler.transform(va_df[num_cols].values.astype(np.float32)).astype(np.float32)
    X_te_num = scaler.transform(te_df[num_cols].values.astype(np.float32)).astype(np.float32)

    def pack_cats(dframe):
        return np.column_stack([
            dframe["station_code"].values,
            dframe["hour"].values,
            dframe["day_of_week"].values,
            dframe["borough_code"].values,
        ]).astype(np.int64)

    X_tr_cat, X_va_cat, X_te_cat = pack_cats(tr_df), pack_cats(va_df), pack_cats(te_df)

    # Keep split tensors directly on GPU (2.7M x ~20 float32 ~ 220 MB, easily fits 15 GB T4 VRAM -> 10x faster epochs!)
    t_tr_cat = torch.from_numpy(X_tr_cat).to(DEVICE)
    t_tr_num = torch.from_numpy(X_tr_num).to(DEVICE)
    t_tr_y = torch.from_numpy(y_tr_log).to(DEVICE)

    t_va_cat = torch.from_numpy(X_va_cat).to(DEVICE)
    t_va_num = torch.from_numpy(X_va_num).to(DEVICE)
    t_te_cat = torch.from_numpy(X_te_cat).to(DEVICE)
    t_te_num = torch.from_numpy(X_te_num).to(DEVICE)

    @torch.no_grad()
    def predict_gpu(model, xcat, xnum, bs=32768):
        model.eval()
        out = []
        for s in range(0, len(xcat), bs):
            out.append(model(xcat[s:s+bs], xnum[s:s+bs]).cpu().numpy())
        return np.concatenate(out)

    cfgs = [
        {"hidden": 128, "lr": 2e-3, "dropout": 0.10},
        {"hidden": 256, "lr": 1.5e-3, "dropout": 0.10},
    ]
    tuning_log = []
    best_overall_rmsle = 1e9
    best_state = None
    best_cfg = None
    best_history = None
    best_train_sec = 0.0

    batch_size = 8192
    max_epochs = 24
    patience = 5

    for cfg in cfgs:
        torch.manual_seed(SEED)
        model = EntityEmbeddingMLP(len(station_cats), len(borough_cats), X_tr_num.shape[1],
                                   hidden=cfg["hidden"], dropout=cfg["dropout"]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        loss_fn = nn.MSELoss()

        t0 = time.time()
        n = len(t_tr_y)
        best_ep_val = 1e9
        best_ep_state = None
        best_ep = 0
        no_imp = 0
        history = []

        for ep in range(1, max_epochs + 1):
            model.train()
            perm = torch.randperm(n, device=DEVICE)
            tr_loss_sum = 0.0
            n_batches = 0
            for s in range(0, n, batch_size):
                idx = perm[s:s+batch_size]
                opt.zero_grad(set_to_none=True)
                pred = model(t_tr_cat[idx], t_tr_num[idx])
                loss = loss_fn(pred, t_tr_y[idx])
                loss.backward()
                opt.step()
                tr_loss_sum += float(loss.item())
                n_batches += 1
            sched.step()
            tr_rmsle = math.sqrt(tr_loss_sum / n_batches)
            p_va = predict_gpu(model, t_va_cat, t_va_num)
            va_rmsle = float(np.sqrt(mean_squared_error(y_va_log, p_va)))
            history.append({"epoch": ep, "train_rmsle": round(tr_rmsle, 5), "val_rmsle": round(va_rmsle, 5)})
            if ep == 1 or ep % 5 == 0:
                print(f"    [MLP {scenario_key} h={cfg['hidden']}] ep={ep:02d} train_rmsle={tr_rmsle:.5f} val_rmsle={va_rmsle:.5f}")
            if va_rmsle < best_ep_val - 1e-5:
                best_ep_val = va_rmsle
                best_ep = ep
                best_ep_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        dt = round(time.time() - t0, 2)
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_ep_state.items()})
        p_va = predict_gpu(model, t_va_cat, t_va_num)
        vm = eval_metrics(y_va_raw, p_va)
        n_params = sum(p.numel() for p in model.parameters())
        tuning_log.append({**cfg, "best_epoch": best_ep, "n_params": n_params, "val_rmsle": vm["rmsle"], "val_mae": vm["mae"], "time_sec": dt})
        print(f"  MLP cfg hidden={cfg['hidden']} lr={cfg['lr']} -> ep={best_ep}, val_rmsle={vm['rmsle']:.5f}, val_mae={vm['mae']:.1f} ({dt}s)")
        if vm["rmsle"] < best_overall_rmsle:
            best_overall_rmsle = vm["rmsle"]
            best_state = best_ep_state
            best_cfg = {**cfg, "best_epoch": best_ep, "n_params": n_params}
            best_history = history
            best_train_sec = dt

    # Final evaluation of winning PyTorch config
    final_model = EntityEmbeddingMLP(len(station_cats), len(borough_cats), X_tr_num.shape[1],
                                     hidden=best_cfg["hidden"], dropout=best_cfg["dropout"]).to(DEVICE)
    final_model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    p_va = predict_gpu(final_model, t_va_cat, t_va_num)
    t_inf = time.time()
    p_te = predict_gpu(final_model, t_te_cat, t_te_num)
    inf_sec = round(time.time() - t_inf, 3)

    res = {
        "best_params": best_cfg,
        "train_time_sec": best_train_sec,
        "infer_time_sec": inf_sec,
        "val": eval_metrics(y_va_raw, p_va),
        "test": eval_metrics(y_te_raw, p_te),
        "history": best_history,
    }
    results["scenarios"][scenario_key]["PyTorch_MLP"] = res
    results["tuning"][f"PyTorch_MLP_{scenario_key}"] = tuning_log
    test_preds[(scenario_key, "PyTorch_MLP")] = p_te.astype(np.float32)
    print(f"PyTorch_MLP [{scenario_key}] BEST | Val RMSLE={res['val']['rmsle']:.4f} | Test RMSLE={res['test']['rmsle']:.4f}, MAE={res['test']['mae']:.1f}, WAPE={res['test']['wape_pct']:.2f}%")

    # Free GPU memory cleanly
    del t_tr_cat, t_tr_num, t_tr_y, t_va_cat, t_va_num, t_te_cat, t_te_num, final_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# RUN ALL 4 MODELS ON BOTH SCENARIO A (Calendar/Location/Holiday) & SCENARIO B (+Lags)
# ==============================================================================
run_ridge("A", include_lags=False)
lgbm_A = run_lgbm("A", FEATS_A)
xgb_A = run_xgb("A", FEATS_A)
run_pytorch_mlp("A", include_lags=False)

run_ridge("B", include_lags=True)
lgbm_B = run_lgbm("B", FEATS_B)
xgb_B = run_xgb("B", FEATS_B)
run_pytorch_mlp("B", include_lags=True)


# ==============================================================================
# ABLATION PROOFS (Directly answering Tubes 1 recommendations!)
# ==============================================================================
print("\n=== RUNNING ABLATION PROOFS (Target Transform & Holiday Feature) ===")
# 1) Raw target vs log_ridership target on LightGBM Scenario A (same best hyperparams!)
p_a_cfg = {k: v for k, v in results["scenarios"]["A"]["LightGBM"]["best_params"].items() if k != "best_iteration"}
t0 = time.time()
lgbm_raw_target = lgb.LGBMRegressor(
    objective="regression", learning_rate=0.10, n_estimators=1000, max_bin=127,
    subsample_freq=1, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1, **p_a_cfg
)
lgbm_raw_target.fit(tr_df[FEATS_A], y_tr_raw, eval_set=[(va_df[FEATS_A], y_va_raw)], callbacks=[lgb.early_stopping(35, verbose=False)])
p_te_raw_target = lgbm_raw_target.predict(te_df[FEATS_A])
results["ablations"]["target_transform_lgbm_A"] = {
    "train_on_raw_ridership": eval_metrics_from_raw(y_te_raw, p_te_raw_target),
    "train_on_log_ridership": results["scenarios"]["A"]["LightGBM"]["test"],
    "raw_best_iteration": int(lgbm_raw_target.best_iteration_),
    "time_sec": round(time.time() - t0, 2),
}
print("Ablation Target Transform (Test):", json.dumps(results["ablations"]["target_transform_lgbm_A"], indent=2))

# 2) Holiday feature ablation on Scenario A (LightGBM with vs without is_us_holiday)
feats_no_hol = [f for f in FEATS_A if f != "is_us_holiday"]
lgbm_no_hol = lgb.LGBMRegressor(
    objective="regression", learning_rate=0.10, n_estimators=1000, max_bin=127,
    subsample_freq=1, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1, **p_a_cfg
)
lgbm_no_hol.fit(tr_df[feats_no_hol], y_tr_log, eval_set=[(va_df[feats_no_hol], y_va_log)], callbacks=[lgb.early_stopping(35, verbose=False)])
p_te_no_hol = lgbm_no_hol.predict(te_df[feats_no_hol])
hol_mask_te = te_df["is_us_holiday"].values == 1
results["ablations"]["holiday_feature_lgbm_A"] = {
    "all_test_without_holiday": eval_metrics(y_te_raw, p_te_no_hol),
    "all_test_with_holiday": results["scenarios"]["A"]["LightGBM"]["test"],
    "holidays_only_without_feature": eval_metrics(y_te_raw[hol_mask_te], p_te_no_hol[hol_mask_te]),
    "holidays_only_with_feature": eval_metrics(y_te_raw[hol_mask_te], test_preds[("A", "LightGBM")][hol_mask_te]),
    "n_holiday_test_rows": int(hol_mask_te.sum()),
}
print("Ablation Holiday Feature (Test Holidays Only):", json.dumps(results["ablations"]["holiday_feature_lgbm_A"], indent=2))


# ==============================================================================
# DEEP ERROR ANALYSIS & SHAP ON BEST OVERALL MODEL (Scenario B winner + Scenario A winner)
# ==============================================================================
best_A_name = min(results["scenarios"]["A"], key=lambda k: results["scenarios"]["A"][k]["val"]["rmsle"])
best_B_name = min(results["scenarios"]["B"], key=lambda k: results["scenarios"]["B"][k]["val"]["rmsle"])
best_A_test = min(results["scenarios"]["A"], key=lambda k: results["scenarios"]["A"][k]["test"]["rmsle"])
best_B_test = min(results["scenarios"]["B"], key=lambda k: results["scenarios"]["B"][k]["test"]["rmsle"])
results["best_models"] = {
    "A": best_A_name,
    "B": best_B_name,
    "A_by_test": best_A_test,
    "B_by_test": best_B_test,
}
print(f"\nWinners (selected by Val RMSLE) -> Scenario A: {best_A_name} | Scenario B: {best_B_name}")
print(f"Winners (observed on Test RMSLE) -> Scenario A: {best_A_test} | Scenario B: {best_B_test}")

# Detailed error breakdown for best Scenario B model (and comparison with Scenario A best)
te_eval = te_df[["transit_timestamp", "station_complex_id", "station_complex", "borough", "hour", "day_of_week", "is_weekend", "is_us_holiday", "ridership", "log_ridership"]].copy()
te_eval["pred_log_B"] = test_preds[("B", best_B_name)]
te_eval["pred_raw_B"] = np.expm1(np.clip(te_eval["pred_log_B"], 0, 12))
te_eval["pred_log_A"] = test_preds[("A", best_A_name)]
te_eval["pred_raw_A"] = np.expm1(np.clip(te_eval["pred_log_A"], 0, 12))
te_eval["abs_err_B"] = np.abs(te_eval["ridership"] - te_eval["pred_raw_B"])
te_eval["err_B"] = te_eval["pred_raw_B"] - te_eval["ridership"]

# By borough
err_borough = {}
for bname, g in te_eval.groupby("borough", observed=True):
    err_borough[str(bname)] = {
        "rows": int(len(g)),
        "mean_actual": round(float(g["ridership"].mean()), 1),
        "A": eval_metrics(g["ridership"].values, g["pred_log_A"].values),
        "B": eval_metrics(g["ridership"].values, g["pred_log_B"].values),
    }

# By day type (Weekday regular vs Weekend vs US Holiday)
def day_cat(r):
    if r["is_us_holiday"] == 1:
        return "US Holiday (Veterans & Thanksgiving)"
    return "Weekend" if r["is_weekend"] == 1 else "Regular Weekday"

te_eval["day_cat"] = np.where(te_eval["is_us_holiday"] == 1, "US Federal Holiday",
                     np.where(te_eval["is_weekend"] == 1, "Weekend", "Regular Weekday"))
err_daycat = {}
for dc, g in te_eval.groupby("day_cat"):
    err_daycat[dc] = {
        "rows": int(len(g)),
        "mean_actual": round(float(g["ridership"].mean()), 1),
        "A": eval_metrics(g["ridership"].values, g["pred_log_A"].values),
        "B": eval_metrics(g["ridership"].values, g["pred_log_B"].values),
    }

# By Hub tier (Top 10 stations in Train vs Other 418)
top10_ids = set(tr_df.groupby("station_complex_id", observed=True)["ridership"].sum().nlargest(10).index.astype(str))
te_eval["hub_tier"] = np.where(te_eval["station_complex_id"].astype(str).isin(top10_ids), "Top 10 Hubs", "Other 418 Complexes")
err_hub = {}
for ht, g in te_eval.groupby("hub_tier"):
    err_hub[ht] = {
        "rows": int(len(g)),
        "mean_actual": round(float(g["ridership"].mean()), 1),
        "A": eval_metrics(g["ridership"].values, g["pred_log_A"].values),
        "B": eval_metrics(g["ridership"].values, g["pred_log_B"].values),
    }

# By hour of day (0-23)
err_hour = {}
for h, g in te_eval.groupby("hour"):
    err_hour[int(h)] = {
        "mean_actual": round(float(g["ridership"].mean()), 1),
        "rmsle_A": eval_metrics(g["ridership"].values, g["pred_log_A"].values)["rmsle"],
        "rmsle_B": eval_metrics(g["ridership"].values, g["pred_log_B"].values)["rmsle"],
        "wape_A": eval_metrics(g["ridership"].values, g["pred_log_A"].values)["wape_pct"],
        "wape_B": eval_metrics(g["ridership"].values, g["pred_log_B"].values)["wape_pct"],
    }

# Worst test days (check Thanksgiving & Black Friday!) — vectorized agg (pandas-version agnostic)
te_eval["date_str"] = te_eval["transit_timestamp"].dt.strftime("%Y-%m-%d")
te_eval["abs_err_A"] = np.abs(te_eval["ridership"] - te_eval["pred_raw_A"])
daily_te = te_eval.groupby("date_str", as_index=True).agg(
    actual_sum=("ridership", "sum"),
    pred_A_sum=("pred_raw_A", "sum"),
    pred_B_sum=("pred_raw_B", "sum"),
    abs_err_A_sum=("abs_err_A", "sum"),
    abs_err_B_sum=("abs_err_B", "sum"),
    is_holiday=("is_us_holiday", "first"),
)
daily_te["actual_sum"] = daily_te["actual_sum"].astype(int)
daily_te["pred_A_sum"] = daily_te["pred_A_sum"].round().astype(int)
daily_te["pred_B_sum"] = daily_te["pred_B_sum"].round().astype(int)
daily_te["wape_A"] = (daily_te["abs_err_A_sum"] / daily_te["actual_sum"] * 100.0).round(2)
daily_te["wape_B"] = (daily_te["abs_err_B_sum"] / daily_te["actual_sum"] * 100.0).round(2)
daily_te["is_holiday"] = daily_te["is_holiday"].astype(int)
daily_cols = ["actual_sum", "pred_A_sum", "pred_B_sum", "wape_A", "wape_B", "is_holiday"]
worst_days = (
    daily_te[daily_cols]
    .sort_values("wape_B", ascending=False)
    .head(8)
    .reset_index()
    .rename(columns={"date_str": "date"})
    .to_dict(orient="records")
)
daily_test_records = (
    daily_te[daily_cols]
    .reset_index()
    .rename(columns={"date_str": "date"})
    .to_dict(orient="records")
)

results["error_analysis"] = {
    "by_borough": err_borough,
    "by_day_category": err_daycat,
    "by_hub_tier": err_hub,
    "by_hour": err_hour,
    "worst_test_days": worst_days,
    "daily_test_series": daily_test_records,
}

# TreeSHAP on LightGBM Scenario B (10,000 stratified test sample)
print("\n=== COMPUTING SHAP VALUES (LightGBM Scenario B, n=10,000) ===")
shap_sample = te_df[FEATS_B].sample(10_000, random_state=SEED)
shap_raw = lgbm_B.booster_.predict(shap_sample, pred_contrib=True)  # native exact TreeSHAP from LightGBM!
shap_vals = shap_raw[:, :-1]  # last column is base value
mean_abs_shap = pd.Series(np.abs(shap_vals).mean(axis=0), index=FEATS_B).sort_values(ascending=False)
results["shap_lgbm_B_mean_abs"] = mean_abs_shap.round(5).to_dict()
print("Top 10 SHAP (mean |SHAP| on log_ridership):")
print(mean_abs_shap.head(10))

# Also compute native LightGBM TreeSHAP on Scenario A
shap_sample_A = te_df[FEATS_A].sample(10_000, random_state=SEED)
shap_vals_A = lgbm_A.booster_.predict(shap_sample_A, pred_contrib=True)[:, :-1]
mean_abs_shap_A = pd.Series(np.abs(shap_vals_A).mean(axis=0), index=FEATS_A).sort_values(ascending=False)
results["shap_lgbm_A_mean_abs"] = mean_abs_shap_A.round(5).to_dict()


# ==============================================================================
# GENERATE PUBLICATION-GRADE MATPLOTLIB PLOTS (Exact notebook style!)
# ==============================================================================
print("\n=== GENERATING FIGURES ===")

# Fig 1: Model comparison across Scenario A vs B (Test RMSLE & Test WAPE %)
models_order = ["Ridge", "LightGBM", "XGBoost", "PyTorch_MLP"]
model_labels = ["Ridge\n(Linear)", "LightGBM\n(Leaf GBDT)", "XGBoost\n(Depth GBDT)", "PyTorch MLP\n(Embeddings)"]
x = np.arange(len(models_order))
w = 0.35

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
rmsle_A = [results["scenarios"]["A"][m]["test"]["rmsle"] for m in models_order]
rmsle_B = [results["scenarios"]["B"][m]["test"]["rmsle"] for m in models_order]
b1 = ax1.bar(x - w/2, rmsle_A, w, label="Scenario A (Calendar + Location)", color="tab:blue")
b2 = ax1.bar(x + w/2, rmsle_B, w, label="Scenario B (+ Historical Lags)", color="tab:orange")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
ax1.set_title("Test RMSLE by Model Family (Lower is Better)")
ax1.set_xticks(x)
ax1.set_xticklabels(model_labels)
ax1.set_ylabel("RMSLE (log1p scale)")
ax1.set_ylim(0, max(max(rmsle_A), max(rmsle_B)) * 1.18)
ax1.legend(loc="upper right", fontsize=8.5)

wape_A = [results["scenarios"]["A"][m]["test"]["wape_pct"] for m in models_order]
wape_B = [results["scenarios"]["B"][m]["test"]["wape_pct"] for m in models_order]
b3 = ax2.bar(x - w/2, wape_A, w, label="Scenario A (Calendar + Location)", color="tab:blue")
b4 = ax2.bar(x + w/2, wape_B, w, label="Scenario B (+ Historical Lags)", color="tab:orange")
for bars in (b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
ax2.set_title("Test WAPE (%) on Rider Scale (Lower is Better)")
ax2.set_xticks(x)
ax2.set_xticklabels(model_labels)
ax2.set_ylabel("WAPE (%)")
ax2.set_ylim(0, max(max(wape_A), max(wape_B)) * 1.18)
ax2.legend(loc="upper right", fontsize=8.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_01_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

# Fig 2: PyTorch MLP Learning Curves (Scenario A & B)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8))
for ax, sk, title in [(ax1, "A", "PyTorch MLP — Scenario A (No Lags)"), (ax2, "B", "PyTorch MLP — Scenario B (+ Lags)")]:
    hist = results["scenarios"][sk]["PyTorch_MLP"]["history"]
    eps = [h["epoch"] for h in hist]
    ax.plot(eps, [h["train_rmsle"] for h in hist], marker="o", ms=4, label="Train RMSLE", color="tab:blue")
    ax.plot(eps, [h["val_rmsle"] for h in hist], marker="s", ms=4, label="Validation RMSLE", color="tab:orange")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSLE")
    ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_02_pytorch_learning_curves.png", dpi=150, bbox_inches="tight")
plt.close()

# Fig 3: Native TreeSHAP Feature Importance (Scenario A vs B top 10)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
sA = mean_abs_shap_A.head(10).sort_values()
sA.plot(kind="barh", ax=ax1, color="tab:blue", title="Mean |SHAP| — LightGBM Scenario A")
ax1.set_xlabel("Mean |SHAP value| (log1p ridership)")
for i, v in enumerate(sA):
    ax1.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
ax1.set_xlim(0, sA.max() * 1.18)

sB = mean_abs_shap.head(10).sort_values()
sB.plot(kind="barh", ax=ax2, color="tab:orange", title="Mean |SHAP| — LightGBM Scenario B")
ax2.set_xlabel("Mean |SHAP value| (log1p ridership)")
for i, v in enumerate(sB):
    ax2.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
ax2.set_xlim(0, sB.max() * 1.18)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_03_shap_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# Fig 4: Actual vs Predicted + Residuals on Test (20,000 random sample, Scenario B winner)
samp = te_eval.sample(20_000, random_state=SEED)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
ax1.scatter(samp["log_ridership"], samp["pred_log_B"], s=3, alpha=0.18, color="tab:blue")
lims = [0, 10.5]
ax1.plot(lims, lims, "k--", linewidth=1.2, label="Perfect prediction (y = x)")
ax1.set(title=f"Actual vs Predicted ({best_B_name}, Scenario B)", xlabel="Actual log(1 + riders)", ylabel="Predicted log(1 + riders)", xlim=lims, ylim=lims)
ax1.legend(loc="upper left", fontsize=8.5)

log_resid = samp["pred_log_B"] - samp["log_ridership"]
ax2.hist(log_resid, bins=70, range=(-2.0, 2.0), color="tab:orange", alpha=0.85, edgecolor="none")
ax2.axvline(0, color="black", linestyle="--", linewidth=1.1)
ax2.set(title=f"Log-Scale Residual Distribution (mean={log_resid.mean():.3f}, std={log_resid.std():.3f})",
        xlabel="Predicted − Actual log(1 + riders)", ylabel="Station-hours (sample n=20,000)")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_04_actual_vs_pred_residuals.png", dpi=150, bbox_inches="tight")
plt.close()

# Fig 5: Error Analysis by Hour of Day & Test Daily Time Series (Actual vs Scenario A & B)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.0))
hrs = list(range(24))
ax1.plot(hrs, [err_hour[h]["wape_A"] for h in hrs], marker="o", ms=4, label=f"Scenario A ({best_A_name})", color="tab:blue")
ax1.plot(hrs, [err_hour[h]["wape_B"] for h in hrs], marker="s", ms=4, label=f"Scenario B ({best_B_name})", color="tab:orange")
ax1.set(title="Test WAPE (%) by Hour of Day", xlabel="Hour of day (local time)", ylabel="WAPE (%)", xticks=range(0, 24, 2))
ax1.legend(fontsize=8.5)

dates_te = pd.to_datetime(daily_te.index)
ax2.plot(dates_te, daily_te["actual_sum"] / 1e6, color="black", linewidth=2.0, label="Actual")
ax2.plot(dates_te, daily_te["pred_A_sum"] / 1e6, color="tab:blue", linestyle="--", linewidth=1.5, label=f"Scenario A ({best_A_name})")
ax2.plot(dates_te, daily_te["pred_B_sum"] / 1e6, color="tab:orange", linewidth=1.6, label=f"Scenario B ({best_B_name})")
ax2.set(title="Held-Out Test Period: Daily Total Ridership (Nov–Dec 2026)", ylabel="Million riders / day")
ax2.tick_params(axis="x", rotation=25)
ax2.legend(fontsize=8.2, loc="lower left")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_05_error_by_hour_and_daily_test.png", dpi=150, bbox_inches="tight")
plt.close()

# Fig 6: Error by Day Category (Regular Weekday vs Weekend vs US Holiday) & Borough
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.0))
dc_order = ["Regular Weekday", "Weekend", "US Federal Holiday"]
xd = np.arange(len(dc_order))
ax1.bar(xd - 0.18, [err_daycat[c]["A"]["wape_pct"] for c in dc_order], 0.35, label=f"Scenario A ({best_A_name})", color="tab:blue")
ax1.bar(xd + 0.18, [err_daycat[c]["B"]["wape_pct"] for c in dc_order], 0.35, label=f"Scenario B ({best_B_name})", color="tab:orange")
ax1.set(title="Test WAPE (%) by Day Category", ylabel="WAPE (%)")
ax1.set_xticks(xd)
ax1.set_xticklabels(["Regular\nWeekday", "Weekend", "US Federal\nHoliday"])
for i, c in enumerate(dc_order):
    ax1.text(i - 0.18, err_daycat[c]["A"]["wape_pct"] + 0.6, f"{err_daycat[c]['A']['wape_pct']:.1f}%", ha="center", fontsize=8.5)
    ax1.text(i + 0.18, err_daycat[c]["B"]["wape_pct"] + 0.6, f"{err_daycat[c]['B']['wape_pct']:.1f}%", ha="center", fontsize=8.5)
ax1.set_ylim(0, max(max(err_daycat[c]["A"]["wape_pct"], err_daycat[c]["B"]["wape_pct"]) for c in dc_order) * 1.22)
ax1.legend(fontsize=8.5)

bo_order = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
xb = np.arange(len(bo_order))
ax2.bar(xb - 0.18, [err_borough[b]["A"]["wape_pct"] for b in bo_order], 0.35, label=f"Scenario A ({best_A_name})", color="tab:blue")
ax2.bar(xb + 0.18, [err_borough[b]["B"]["wape_pct"] for b in bo_order], 0.35, label=f"Scenario B ({best_B_name})", color="tab:orange")
ax2.set(title="Test WAPE (%) by Borough", ylabel="WAPE (%)")
ax2.set_xticks(xb)
ax2.set_xticklabels(bo_order, rotation=15)
for i, b in enumerate(bo_order):
    ax2.text(i - 0.18, err_borough[b]["A"]["wape_pct"] + 0.5, f"{err_borough[b]['A']['wape_pct']:.1f}%", ha="center", fontsize=8)
    ax2.text(i + 0.18, err_borough[b]["B"]["wape_pct"] + 0.5, f"{err_borough[b]['B']['wape_pct']:.1f}%", ha="center", fontsize=8)
ax2.set_ylim(0, max(max(err_borough[b]["A"]["wape_pct"], err_borough[b]["B"]["wape_pct"]) for b in bo_order) * 1.22)
ax2.legend(fontsize=8.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_06_error_by_daycat_borough.png", dpi=150, bbox_inches="tight")
plt.close()

results["total_pipeline_sec"] = round(time.time() - t_all, 1)
(RES_DIR / "modeling_results.json").write_text(json.dumps(results, indent=2))
print(f"\nALL MODELING, ABLATIONS, SHAP & PLOTS COMPLETED IN {results['total_pipeline_sec']}s!")
