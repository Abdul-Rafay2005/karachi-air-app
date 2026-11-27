"""Step 1 - Load and inspect the raw OpenWeatherMap files, then build processed tables.

Nothing is invented: -9999 codes become NaN, days with too few hours stay NaN,
and no gap is filled with made-up values.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import *  # noqa


def find_raw_files(raw_dir: Path = RAW_DIR):
    """Return the 11 location xlsx files (extracting the zip first if needed)."""
    files = sorted(raw_dir.rglob("karachi_*_openweather_*.xlsx"))
    if not files:
        for z in raw_dir.glob("*.zip"):
            with zipfile.ZipFile(z) as zf:
                zf.extractall(raw_dir)
        files = sorted(raw_dir.rglob("karachi_*_openweather_*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No karachi_*_openweather_*.xlsx files found under {raw_dir}")
    return files


def load_location(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def main():
    files = find_raw_files()
    quality = {"files": {}, "notes": []}
    hourly = {}
    for f in files:
        df = load_location(f)
        loc = str(df["location"].iloc[0])
        n_code = {p: int((df[c] == MISSING_CODE).sum()) for p, c in RAW_COLS.items()}
        for c in RAW_COLS.values():
            df.loc[df[c] == MISSING_CODE, c] = np.nan
        n_nan = {p: int(df[c].isna().sum()) for p, c in RAW_COLS.items()}
        full = pd.date_range(df["datetime"].min(), df["datetime"].max(), freq="h")
        quality["files"][loc] = {
            "file": f.name, "rows": int(len(df)),
            "start": str(df["datetime"].min()), "end": str(df["datetime"].max()),
            "latitude": float(df["latitude"].iloc[0]), "longitude": float(df["longitude"].iloc[0]),
            "duplicate_timestamps": int(df["datetime"].duplicated().sum()),
            "missing_hours_in_range": int(len(full.difference(df["datetime"]))),
            "-9999_codes_per_pollutant": n_code,
            "missing_values_after_cleaning": n_nan,
            "max_value": {p: float(df[c].max()) for p, c in RAW_COLS.items()},
            "zero_hours": {p: int((df[c] == 0).sum()) for p, c in RAW_COLS.items()},
        }
        hourly[loc] = df
        print(f"loaded {loc}: {len(df):,} rows")

    # --- find locations that carry identical pollutant series -> groups -------------
    def fingerprint(df):
        vals = df.sort_values("datetime")[["datetime"] + list(RAW_COLS.values())]
        return hashlib.md5(pd.util.hash_pandas_object(vals, index=False).values.tobytes()).hexdigest()

    by_fp = {}
    for loc, df in hourly.items():
        by_fp.setdefault(fingerprint(df), []).append(loc)
    groups = sorted((sorted(v) for v in by_fp.values()), key=lambda v: v[0])
    rows = []
    for i, members in enumerate(groups, 1):
        for loc in members:
            q = quality["files"][loc]
            rows.append({"location": loc, "group": f"G{i}", "latitude": q["latitude"],
                         "longitude": q["longitude"],
                         "group_members": ", ".join(m.replace("_", " ") for m in members)})
    loc_map = pd.DataFrame(rows)
    loc_map["label"] = loc_map["location"].str.replace("_", " ")
    loc_map.to_csv(LOCATION_MAP_CSV, index=False)
    quality["groups"] = {f"G{i}": m for i, m in enumerate(groups, 1)}
    quality["notes"].append(
        f"{len(hourly)} location files contain only {len(groups)} distinct pollutant datasets "
        "(locations in a group have identical values for every hour).")
    print(loc_map[["location", "group"]])

    # --- one representative hourly series per group ---------------------------------
    daily_parts, profile_parts = [], []
    for i, members in enumerate(groups, 1):
        g = f"G{i}"
        df = hourly[members[0]].sort_values("datetime").set_index("datetime")[list(RAW_COLS.values())]
        df.columns = POLLUTANTS
        df["date"] = df.index.floor("D")
        cnt = df.groupby("date")[POLLUTANTS].count()
        daily = df.groupby("date")[POLLUTANTS].mean()
        daily = daily.where(cnt >= MIN_HOURS_PER_DAY)          # too few hours -> stay missing
        daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
        daily.index.name = "date"
        daily["group"] = g
        daily_parts.append(daily.reset_index())

        # typical hour-of-day shape: mean(hourly) / mean(daily) by month x hour
        d = df.copy()
        d["month"] = d.index.month
        d["hour"] = d.index.hour
        dm = d.groupby(["month", "hour"])[POLLUTANTS].mean()
        mm = d.groupby("month")[POLLUTANTS].mean()
        ratio = dm / mm.reindex(dm.index.get_level_values("month")).values
        ratio["group"] = g
        profile_parts.append(ratio.reset_index())

    daily_all = pd.concat(daily_parts, ignore_index=True)
    daily_all.to_csv(DAILY_CSV, index=False)
    pd.concat(profile_parts, ignore_index=True).to_csv(HOURLY_PROFILE_CSV, index=False)

    quality["daily"] = {
        "first_day": str(daily_all["date"].min().date()), "last_day": str(daily_all["date"].max().date()),
        "days_per_group": int(daily_all[daily_all.group == "G1"].shape[0]),
        "missing_days_per_pollutant": {p: int(daily_all[p].isna().sum()) for p in POLLUTANTS},
    }
    quality["notes"] += [
        "Source is modelled OpenWeatherMap data (not monitor readings).",
        "No health / disease data exist in the Karachi files. Disease records cannot be matched by "
        "location and date, so no supervised disease model can be trained.",
        "Extreme spikes (e.g. PM2.5 > 2000 ug/m3) are kept as delivered, not edited.",
    ]
    REPORT_DIR.mkdir(exist_ok=True)
    QUALITY_JSON.write_text(json.dumps(quality, indent=2, default=str))
    print(json.dumps(quality["daily"], indent=2))


if __name__ == "__main__":
    main()
