"""Feature engineering + prediction helpers shared by training and the Streamlit app.

Method: direct multi-horizon forecasting of DAILY mean pollutant levels.
For a forecast origin day o (the last observed day) and a horizon h (days ahead), the
model sees only information up to o (recent levels/rolling means of all 6 pollutants),
the horizon h, the target day's season, and the area group.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import *  # noqa

GROUPS = ["G1", "G2", "G3", "G4", "G5"]
ORIGIN_FEATURES = [f"{p}_{s}" for p in POLLUTANTS for s in ("last", "m7", "m30", "m90")]
FEATURES = ORIGIN_FEATURES + ["horizon", "doy_sin", "doy_cos", "month"] + [f"grp_{g}" for g in GROUPS]

# Global cache to avoid recomputing rolling statistics over thousands of rows on every query
_ORIGIN_CACHE = {}
_LAST_OBS_CACHE = {}


def features_for(pol: str):
    """Compact per-pollutant feature set: that pollutant's own recent levels + horizon + season + area.
    (Using all six pollutants' lags overfitted in testing - see README.)"""
    own = [f"{pol}_{s}" for s in ("last", "m7", "m30", "m90")]
    return own + ["horizon", "doy_sin", "doy_cos", "month"] + [f"grp_{g}" for g in GROUPS]


def load_daily(path=DAILY_CSV) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def origin_features(dg: pd.DataFrame) -> pd.DataFrame:
    """dg: one group's daily frame indexed by date (daily, continuous). Backward-looking only."""
    out = pd.DataFrame(index=dg.index)
    for p in POLLUTANTS:
        s = dg[p]
        out[f"{p}_last"] = s.ffill(limit=3)
        out[f"{p}_m7"] = s.rolling(7, min_periods=3).mean()
        out[f"{p}_m30"] = s.rolling(30, min_periods=10).mean()
        out[f"{p}_m90"] = s.rolling(90, min_periods=30).mean()
    return out


def season_features(dates) -> pd.DataFrame:
    d = pd.DatetimeIndex(dates)
    doy = d.dayofyear.values
    return pd.DataFrame({"doy_sin": np.sin(2 * np.pi * doy / 365.25),
                         "doy_cos": np.cos(2 * np.pi * doy / 365.25),
                         "month": d.month.values}, index=range(len(d)))


def make_matrix(origins: pd.DataFrame, group: str, origin_dates, horizons, targets: pd.DataFrame = None):
    """Rows = (origin day, horizon). If `targets` (daily frame) given, adds target columns."""
    rows = []
    for h in horizons:
        o = pd.DatetimeIndex(origin_dates)
        t = o + pd.Timedelta(days=int(h))
        X = origins.loc[o, ORIGIN_FEATURES].reset_index(drop=True)
        X["horizon"] = h
        X = pd.concat([X, season_features(t)], axis=1)
        for g in GROUPS:
            X[f"grp_{g}"] = 1 if g == group else 0
        X["group"] = group
        X["origin_date"] = o.values
        X["target_date"] = t.values
        if targets is not None:
            tv = targets.reindex(t)[POLLUTANTS].reset_index(drop=True)
            for p in POLLUTANTS:
                X[f"y_{p}"] = tv[p].values
        rows.append(X)
    return pd.concat(rows, ignore_index=True)


def last_observed_day(dg: pd.DataFrame) -> pd.Timestamp:
    ok = dg[POLLUTANTS].notna().all(axis=1)
    return ok[ok].index.max()


def get_cached_origin(group: str, daily: pd.DataFrame):
    """Retrieve precomputed origin feature vector and last observed day for a group."""
    if group not in _ORIGIN_CACHE:
        dg = daily[daily.group == group].set_index("date")[POLLUTANTS]
        origin = last_observed_day(dg)
        of = origin_features(dg)
        _ORIGIN_CACHE[group] = of.loc[[origin], ORIGIN_FEATURES].values
        _LAST_OBS_CACHE[group] = origin
    return _LAST_OBS_CACHE[group], _ORIGIN_CACHE[group]


def load_models(model_dir=MODEL_DIR):
    """RF models: joblib. XGBoost models: native JSON (portable across XGBoost versions/OS)."""
    import joblib
    from xgboost import XGBRegressor
    reg = {}
    try:
        for pol in POLLUTANTS:
            reg[("rf", pol)] = joblib.load(Path(model_dir) / f"rf_{pol}.joblib")
            m = XGBRegressor()
            m.load_model(str(Path(model_dir) / f"xgb_{pol}.json"))
            reg[("xgb", pol)] = {"model": m, "features": features_for(pol), "pollutant": pol}
    except Exception as e:
        raise RuntimeError(f"Could not load saved models ({e}). They may have been built with different "
                           "scikit-learn/XGBoost versions. Run `python src/train.py` (about 5 minutes) "
                           "to rebuild them on this machine.") from e
    return reg


def forecast_group(group: str, dates, daily: pd.DataFrame, models: dict, best: dict, model_choice: str = "ensemble") -> pd.DataFrame:
    """Predict daily mean pollutant levels for `dates` (all after the last observed day).
    Supports:
      - 'ensemble': robust average of XGBoost and Random Forest (eliminates step-function plateaus)
      - 'best': lowest pooled RMSE from backtest
      - 'xgb': XGBoost Regressor
      - 'rf': Random Forest Regressor
    Returns DataFrame indexed by date with POLLUTANTS and 'horizon'."""
    origin, origin_vec = get_cached_origin(group, daily)
    dates = pd.DatetimeIndex(dates)
    horizons = (dates - origin).days.values
    if (horizons < 1).any() or (horizons > MAX_HORIZON).any():
        raise ValueError(f"Forecast horizon must be 1..{MAX_HORIZON} days after {origin.date()}")

    X = pd.DataFrame(np.repeat(origin_vec, len(dates), axis=0), columns=ORIGIN_FEATURES)
    X["horizon"] = horizons
    X = pd.concat([X, season_features(dates)], axis=1)
    for g in GROUPS:
        X[f"grp_{g}"] = 1 if g == group else 0
    X = X[FEATURES]

    out = pd.DataFrame(index=dates)
    for p in POLLUTANTS:
        rf_m = models[("rf", p)]
        xgb_m = models[("xgb", p)]

        if model_choice == "rf":
            pred = rf_m["model"].predict(X[rf_m["features"]])
        elif model_choice == "xgb":
            pred = xgb_m["model"].predict(X[xgb_m["features"]])
        elif model_choice == "best":
            best_m = models[(best[p], p)]
            pred = best_m["model"].predict(X[best_m["features"]])
        else:
            # Ensemble (default): smooth, robust, avoids shallow tree step-function plateaus
            pred_rf = rf_m["model"].predict(X[rf_m["features"]])
            pred_xgb = xgb_m["model"].predict(X[xgb_m["features"]])
            pred = (pred_rf + pred_xgb) / 2.0

        out[p] = np.clip(pred, 0, None)
    out["horizon"] = horizons
    return out


def forecast_all_groups_batch(dates, daily: pd.DataFrame, models: dict, best: dict, model_choice: str = "ensemble") -> dict:
    """Fast batch prediction across all 5 groups in a single matrix pass.
    Returns {group: DataFrame_indexed_by_date}."""
    dates = pd.DatetimeIndex(dates)
    results = {}

    batch_rows = []
    index_tuples = []  # (group, date_idx)

    for g in GROUPS:
        origin, origin_vec = get_cached_origin(g, daily)
        horizons = (dates - origin).days.values
        sf = season_features(dates)

        sub_df = pd.DataFrame(np.repeat(origin_vec, len(dates), axis=0), columns=ORIGIN_FEATURES)
        sub_df["horizon"] = horizons
        sub_df = pd.concat([sub_df, sf], axis=1)
        for gg in GROUPS:
            sub_df[f"grp_{gg}"] = 1 if gg == g else 0
        sub_df["_grp_id"] = g
        sub_df["_target_date"] = dates
        batch_rows.append(sub_df)

    X_all = pd.concat(batch_rows, ignore_index=True)
    preds_dict = {}

    for p in POLLUTANTS:
        rf_m = models[("rf", p)]
        xgb_m = models[("xgb", p)]

        if model_choice == "rf":
            pred = rf_m["model"].predict(X_all[rf_m["features"]])
        elif model_choice == "xgb":
            pred = xgb_m["model"].predict(X_all[xgb_m["features"]])
        elif model_choice == "best":
            best_m = models[(best[p], p)]
            pred = best_m["model"].predict(X_all[best_m["features"]])
        else:
            pred_rf = rf_m["model"].predict(X_all[rf_m["features"]])
            pred_xgb = xgb_m["model"].predict(X_all[xgb_m["features"]])
            pred = (pred_rf + pred_xgb) / 2.0

        preds_dict[p] = np.clip(pred, 0, None)

    for p in POLLUTANTS:
        X_all[p] = preds_dict[p]

    for g in GROUPS:
        g_sub = X_all[X_all["_grp_id"] == g].copy()
        g_sub.index = pd.DatetimeIndex(g_sub["_target_date"])
        results[g] = g_sub[POLLUTANTS + ["horizon"]]

    return results
