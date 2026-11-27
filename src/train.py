"""Step 2 - Train, evaluate and save the pollutant forecasting models (Random Forest + XGBoost).

Evaluation: strict time split. Training rows only use targets <= TRAIN_END; hold-out rows have
targets after TRAIN_END. Baselines: monthly climatology (training years only) and persistence.
Final models are then refitted on ALL available days and saved with joblib.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import *  # noqa
import forecast as fc
import risk

ORIGIN_STEP = 4       # use every 4th origin day (keeps the training table manageable)
SEED = 42


def make_models():
    return {
        "rf": RandomForestRegressor(n_estimators=100, min_samples_leaf=20, max_features=0.5,
                                    n_jobs=-1, random_state=SEED),
        "xgb": XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=20, tree_method="hist",
                            n_jobs=-1, random_state=SEED),
    }


def build_table(daily):
    parts = []
    for g in fc.GROUPS:
        dg = daily[daily.group == g].set_index("date")[POLLUTANTS]
        of = fc.origin_features(dg)
        origins = dg.index[::ORIGIN_STEP]
        origins = origins[of.loc[origins, fc.ORIGIN_FEATURES].notna().all(axis=1).values]
        parts.append(fc.make_matrix(of, g, origins, HORIZONS, targets=dg))
    return pd.concat(parts, ignore_index=True)


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p)), "n": int(len(y))}


def climatology(daily, train_end):
    tr = daily[daily.date <= train_end].copy()
    tr["month"] = tr.date.dt.month
    return tr.groupby(["group", "month"])[POLLUTANTS].mean()


FOLDS = [  # expanding-window backtest: train on targets <= train_end, test on the following period
    ("fold1", "2023-03-31", "2024-03-31"),
    ("fold2", "2024-03-31", "2025-03-31"),
    ("fold3", "2025-03-31", "2026-12-31"),
]


def main():
    t0 = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    daily = fc.load_daily()
    table = build_table(daily)
    print("training table:", table.shape)
    links = risk.load_links()
    wmap = risk.disease_weights(links)
    order = {"Low": 0, "Moderate": 1, "High": 2}

    results = {"setup": {
        "method": "Expanding-window time-series backtest (no shuffling, no future data in training)",
        "folds": [{"name": n, "train_targets_up_to": a, "test_targets": f"{a} (exclusive) to {b}"} for n, a, b in FOLDS],
        "last_day_in_data": str(daily.date.max().date()),
        "horizons_days": HORIZONS, "origin_step_days": ORIGIN_STEP, "features": "own-pollutant last/7d/30d/90d means + horizon + season + area group (per pollutant model)",
        "target": "daily mean pollutant concentration (ug/m3), direct multi-horizon",
        "baselines": {"climatology": "mean of the same calendar month in the training years, per area group",
                      "persistence_7d_mean": "mean of the last 7 observed days, repeated for every horizon"}},
        "overall": {}, "per_fold": {}, "by_horizon": {}, "intervals": {}, "best_model": {},
        "risk_category_agreement": {}}

    pooled = {p: [] for p in POLLUTANTS}       # per pollutant: list of DataFrames with preds
    cat_acc = {c: {"cp": [], "ca": []} for c in wmap}

    for fname, tr_end, te_end in FOLDS:
        tr_end, te_end = pd.Timestamp(tr_end), pd.Timestamp(te_end)
        tr_mask = table.target_date <= tr_end
        ho = table[(table.target_date > tr_end) & (table.target_date <= te_end)]
        clim = climatology(daily, tr_end)
        results["per_fold"][fname] = {}
        fold_preds = {}
        for pol in POLLUTANTS:
            y_col = f"y_{pol}"
            trn = table[tr_mask & table[y_col].notna()]
            tst = ho[ho[y_col].notna()].copy()
            preds = {}
            for name, mdl in make_models().items():
                mdl.fit(trn[fc.features_for(pol)], trn[y_col])
                preds[name] = np.clip(mdl.predict(tst[fc.features_for(pol)]), 0, None)
            preds["climatology"] = np.array([clim.loc[(g, m), pol] for g, m in
                                             zip(tst.group.values, tst.target_date.dt.month.values)])
            preds["persistence"] = tst[f"{pol}_m7"].values
            results["per_fold"][fname][pol] = {k: metrics(tst[y_col], v) for k, v in preds.items()}
            res_df = tst[["group", "horizon", "target_date", y_col]].rename(columns={y_col: "y"})
            for k, v in preds.items():
                res_df[k] = v
            res_df["fold"] = fname
            pooled[pol].append(res_df)
            fold_preds[pol] = pd.DataFrame(preds, index=tst.index)
            print(f"[{fname}] {pol}: rf RMSE {results['per_fold'][fname][pol]['rf']['RMSE']:.1f} | "
                  f"xgb {results['per_fold'][fname][pol]['xgb']['RMSE']:.1f} | "
                  f"clim {results['per_fold'][fname][pol]['climatology']['RMSE']:.1f} | "
                  f"persist {results['per_fold'][fname][pol]['persistence']['RMSE']:.1f}  ({time.time()-t0:.0f}s)")
        # risk-category agreement for this fold (reference built from this fold's training years only)
        dist = risk.pooled_distribution(daily[daily.date <= tr_end])
        sc_tr = risk.score_frame(daily[daily.date <= tr_end], dist, wmap)
        thr = {c: [float(np.nanpercentile(sc_tr[c], 33.333)), float(np.nanpercentile(sc_tr[c], 66.667))] for c in wmap}
        idx = ho.index
        ok = ho[[f"y_{p}" for p in POLLUTANTS]].notna().all(axis=1)
        idx = idx[ok.values]
        # best algo per pollutant is decided later; use the better fold-level RMSE of rf/xgb here for agreement
        pred_df = pd.DataFrame({p: fold_preds[p].reindex(idx)[min(("rf", "xgb"),
                    key=lambda k: results["per_fold"][fname][p][k]["RMSE"])] for p in POLLUTANTS}).dropna()
        act_df = ho.loc[pred_df.index, [f"y_{p}" for p in POLLUTANTS]]
        act_df.columns = POLLUTANTS
        sp, sa = risk.score_frame(pred_df, dist, wmap), risk.score_frame(act_df, dist, wmap)
        for c in wmap:
            cat_acc[c]["cp"].append(np.array([order[x] for x in risk.categorize(sp[c].values, thr[c])]))
            cat_acc[c]["ca"].append(np.array([order[x] for x in risk.categorize(sa[c].values, thr[c])]))

    # ---- pooled metrics over all folds ----
    for pol in POLLUTANTS:
        df = pd.concat(pooled[pol], ignore_index=True)
        res = {k: metrics(df.y, df[k]) for k in ("rf", "xgb", "climatology", "persistence")}
        best = min(("rf", "xgb"), key=lambda k: res[k]["RMSE"])
        res["best_skill_vs_climatology_MAE"] = float(1 - res[best]["MAE"] / res["climatology"]["MAE"])
        res["best_skill_vs_persistence_MAE"] = float(1 - res[best]["MAE"] / res["persistence"]["MAE"])
        results["overall"][pol] = res
        results["best_model"][pol] = best
        results["by_horizon"][pol], results["intervals"][pol] = {}, {}
        resid = df.y.values - df[best].values
        for lo, hi in HORIZON_BINS:
            m = ((df.horizon >= lo) & (df.horizon <= hi)).values
            if m.sum() < 50:
                continue
            key = f"{lo}-{hi}"
            results["by_horizon"][pol][key] = {k: metrics(df.y.values[m], df[k].values[m])
                                               for k in ("rf", "xgb", "climatology", "persistence")}
            results["intervals"][pol][key] = [float(np.percentile(resid[m], 10)), float(np.percentile(resid[m], 90))]
        print(f"POOLED {pol}: best={best}  " + "  ".join(f"{k}: MAE {v['MAE']:.1f}/RMSE {v['RMSE']:.1f}/R2 {v['R2']:.2f}"
                                                         for k, v in res.items() if isinstance(v, dict)))

    for c in wmap:
        cp, ca = np.concatenate(cat_acc[c]["cp"]), np.concatenate(cat_acc[c]["ca"])
        results["risk_category_agreement"][c] = {
            "exact_match": float((cp == ca).mean()), "within_one_category": float((abs(cp - ca) <= 1).mean()),
            "n": int(len(cp))}
    results["risk_category_agreement_note"] = (
        "Compares exposure-risk categories derived from PREDICTED pollutant levels with those derived from "
        "ACTUAL pollutant levels over the backtest folds. This measures exposure-forecast quality only; it is "
        "NOT disease-prediction accuracy (the project has no health data).")

    # ---- final fit on all available days, save models ----
    print("\nRefitting final models on all data ...")
    for pol in POLLUTANTS:
        trn = table[table[f"y_{pol}"].notna()]
        for name, mdl in make_models().items():
            mdl.fit(trn[fc.features_for(pol)], trn[f"y_{pol}"])
            if name == "xgb":
                mdl.save_model(str(MODEL_DIR / f"xgb_{pol}.json"))      # native format, version-portable
            else:
                joblib.dump({"model": mdl, "features": fc.features_for(pol), "pollutant": pol,
                             "trained_rows": int(len(trn))}, MODEL_DIR / f"rf_{pol}.joblib", compress=3)
    results["setup"]["final_models_note"] = ("Saved models are refitted on ALL available days after the "
                                              "backtest; reported metrics come from the backtest folds.")
    METRICS_JSON.write_text(json.dumps(results, indent=2))
    risk.calibrate(daily, wmap)
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
