"""Literature-based relative disease risk from pollutant exposure.

IMPORTANT: the Karachi files hold NO health data, so disease cases cannot be learned or
predicted. This module only turns (forecast) pollutant levels into a *relative exposure-based
risk index* using the associations listed in pollutant_disease_links.xlsx.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import *  # noqa

CATEGORIES = ["Low", "Moderate", "High"]


def load_links(path=LINKS_XLSX) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Pollutant_to_Disease", keep_default_na=False, na_values=[""])
    df = df.rename(columns={"Disease / outcome (as reported)": "outcome", "Disease category": "category",
                            "Effect value": "value",
                            "Effect measure": "measure", "Unit of effect": "unit"})
    return df


def disease_weights(links: pd.DataFrame) -> dict:
    """{disease_category: {pollutant: n_positive_study_rows}} from the Excel file."""
    pos = links[links["Direction"] == "Positive"]
    out = {}
    for cat, sub in pos.groupby("category"):
        out[cat] = sub.groupby("Pollutant").size().to_dict()
    return out


def non_positive_notes(links: pd.DataFrame) -> dict:
    """{disease_category: ['NO2 (Inverse)', ...]} - pollutants whose results are not simply positive."""
    out = {}
    np_ = links[links["Direction"] != "Positive"]
    for cat, sub in np_.groupby("category"):
        out[cat] = sorted({f"{r.Pollutant} ({r.Direction})" for r in sub.itertuples()})
    return out


def numeric_effects(links: pd.DataFrame) -> list:
    """Effects given as RR/HR/% change 'per 10 ug/m3' -> usable as RR = rr10 ** ((C - Cref)/10)."""
    out = []
    for r in links.itertuples():
        if r.Direction != "Positive" or pd.isna(r.value) or not isinstance(r.unit, str):
            continue
        if not re.search(r"per 10", r.unit):
            continue
        v = float(r.value)
        rr10 = 1 + v / 100 if r.measure == "% change" else v
        out.append({"pollutant": r.Pollutant, "category": r.category, "outcome": r.outcome,
                    "measure": r.measure, "rr_per_10": rr10, "study": r.Study})
    return out


def pooled_distribution(daily: pd.DataFrame) -> dict:
    """Sorted daily values of every pollutant pooled over all Karachi groups (the reference)."""
    return {p: np.sort(daily[p].dropna().values) for p in POLLUTANTS}


def percentile_rank(dist: dict, pollutant: str, values) -> np.ndarray:
    arr = dist[pollutant]
    return np.searchsorted(arr, np.asarray(values, float), side="right") / len(arr)


def composite_score(pcts: dict, weights: dict) -> np.ndarray:
    """Weighted mean percentile (0-1) of the pollutants positively linked to the disease."""
    num, den = 0.0, 0.0
    for pol, w in weights.items():
        num = num + w * np.asarray(pcts[pol], float)
        den += w
    return num / den


def score_frame(df: pd.DataFrame, dist: dict, wmap: dict) -> pd.DataFrame:
    """df has columns POLLUTANTS. Returns one score column per disease category."""
    pcts = {p: percentile_rank(dist, p, df[p].values) for p in POLLUTANTS}
    nanmask = {p: df[p].isna().values for p in POLLUTANTS}
    out = pd.DataFrame(index=df.index)
    for cat, w in wmap.items():
        s = composite_score(pcts, w)
        bad = np.zeros(len(df), bool)
        for p in w:
            bad |= nanmask[p]
        s = np.where(bad, np.nan, s)
        out[cat] = s
    return out


def calibrate(daily: pd.DataFrame, wmap: dict, path=CALIBRATION_JSON) -> dict:
    """Category cut-offs = 33rd / 67th percentile of each disease score over all observed
    Karachi days (all groups pooled), so High means 'in the worst third of Karachi history'."""
    dist = pooled_distribution(daily)
    sc = score_frame(daily, dist, wmap)
    cal = {"method": "terciles of historical composite exposure score (all areas pooled, 2021-2026)",
           "thresholds": {c: [float(np.nanpercentile(sc[c], 33.333)), float(np.nanpercentile(sc[c], 66.667))]
                          for c in sc.columns},
           "reference_median": {p: float(np.median(dist[p])) for p in POLLUTANTS}}
    Path(path).write_text(json.dumps(cal, indent=2))
    return cal


def categorize(score, thr) -> np.ndarray:
    s = np.asarray(score, float)
    out = np.where(s < thr[0], "Low", np.where(s < thr[1], "Moderate", "High")).astype(object)
    out[np.isnan(s)] = "Unknown"
    return out


def relative_risk(effect: dict, conc, ref_median: float) -> np.ndarray:
    """RR vs. a typical Karachi day: rr10 ** ((C - Cref)/10). Log-linear extrapolation."""
    return effect["rr_per_10"] ** ((np.asarray(conc, float) - ref_median) / 10.0)
