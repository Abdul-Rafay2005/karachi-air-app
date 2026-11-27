"""Shared configuration for the Karachi Air Pollution & Disease Risk project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
LINKS_XLSX = ROOT / "data" / "pollutant_disease_links.xlsx"

DAILY_CSV = PROC_DIR / "daily_pollution.csv"
HOURLY_PROFILE_CSV = PROC_DIR / "hourly_profile.csv"
LOCATION_MAP_CSV = PROC_DIR / "location_groups.csv"
QUALITY_JSON = REPORT_DIR / "data_quality.json"
METRICS_JSON = REPORT_DIR / "model_metrics.json"
CALIBRATION_JSON = REPORT_DIR / "risk_calibration.json"

POLLUTANTS = ["PM2.5", "PM10", "CO", "NO2", "SO2", "O3"]
RAW_COLS = {p: f"{p}_ugm3" for p in POLLUTANTS}
MISSING_CODE = -9999

# Forecast horizons (days after the last observed day) the models are trained for
HORIZONS = [1, 2, 3, 4, 5, 6, 7, 10, 14, 18, 21, 25, 28, 35, 42, 50, 60, 75, 90, 105, 120]
MAX_HORIZON = max(HORIZONS)
HORIZON_BINS = [(1, 7), (8, 14), (15, 30), (31, 60), (61, 90), (91, 120)]

# Minimum hourly readings needed for a day to count as observed
MIN_HOURS_PER_DAY = 18

# Time-based hold-out: models are evaluated on target days after this date
TRAIN_END = "2025-03-31"
