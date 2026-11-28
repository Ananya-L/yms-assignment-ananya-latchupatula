#!/usr/bin/env python3
"""YMS Nifty-50 pre-open move predictor. Model is stored in model_bundle.py."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import pandas as pd
from model_bundle import load_models, H10_FEATURES, H19_FEATURES, THRESHOLD


def build_day_features(raw: pd.DataFrame, date: str) -> pd.DataFrame:
    """Mirror the date-local feature calculations used during model training."""
    d = raw.copy()
    if "date" not in d.columns:
        d["date"] = date
    d["date"] = d["date"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(8)
    d["name"] = d["name"].astype(str).str.strip()
    d = d.loc[d.date == date].copy()
    if d.empty:
        raise ValueError(f"No rows for requested date {date}")
    d = d.sort_values("name").reset_index(drop=True)

    for col in ["pclose", "phi", "plo", "vix", "vix_zscore_smooth"]:
        if col not in d.columns:
            d[col] = np.nan
        d[col] = pd.to_numeric(d[col], errors="coerce")

    pc = d["pclose"].where(d["pclose"].gt(0))
    hi = d["phi"].where(d["phi"].gt(0))
    lo = d["plo"].where(d["plo"].gt(0))

    d["prev_up_pct"] = ((hi - pc) / pc).clip(lower=0)
    d["prev_down_pct"] = ((pc - lo) / pc).clip(lower=0)
    d["prev_range"] = ((hi - lo) / pc).clip(lower=0)
    d["prev_max_move_pct"] = d[["prev_up_pct", "prev_down_pct"]].max(axis=1)
    width = (hi - lo).where((hi - lo).gt(0))
    d["close_location"] = ((pc - lo) / width).clip(0, 1)
    d["range_asymmetry"] = (d.prev_up_pct - d.prev_down_pct) / (d.prev_up_pct + d.prev_down_pct + 1e-8)
    d["up_down_ratio"] = (d.prev_up_pct + 1e-5) / (d.prev_down_pct + 1e-5)
    d["log_up_down_ratio"] = np.log(d.up_down_ratio.clip(1e-4, 1e4))
    d["log_range"] = np.log((hi / lo).where((hi > 0) & (lo > 0) & (hi >= lo)))
    d["parkinson_vol"] = d.log_range / np.sqrt(4 * np.log(2))
    d["daily_iv"] = d.vix / 100.0 / np.sqrt(252.0)
    d["iv_to_park"] = d.daily_iv / d.parkinson_vol.replace(0, np.nan)

    # Cross-sectional reference values are computed only from this day's 50 stocks.
    market_range_median = d.prev_range.median()
    d["range_ratio_market"] = d.prev_range / (market_range_median if pd.notna(market_range_median) and market_range_median != 0 else np.nan)
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True, help="Prediction date in YYYYMMDD format")
    ap.add_argument("--historical-info", required=True, help="Directory of date-level *_n50.info.csv files")
    ap.add_argument("--user-historical-info", default="", help="Accepted for evaluator compatibility; unused")
    ap.add_argument("--out-dir", required=True, help="Directory for YYYYMMDD.predictions.csv")
    args = ap.parse_args()

    date = str(args.date).strip()
    if len(date) != 8 or not date.isdigit():
        raise ValueError(f"Invalid --date {date!r}; expected YYYYMMDD")
    hist_dir = Path(args.historical_info)
    info_path = hist_dir / f"{date}_n50.info.csv"
    if not info_path.exists():
        candidates = sorted(hist_dir.glob(f"*{date}*_n50.info.csv"))
        if len(candidates) != 1:
            raise FileNotFoundError(f"Could not identify exactly one historical-info file for {date} in {hist_dir}")
        info_path = candidates[0]

    raw = pd.read_csv(info_path, dtype={"date": str, "name": str})
    if "name" not in raw:
        raise ValueError(f"Missing name column in {info_path}")
    day = build_day_features(raw, date)
    h10_model, h19_model = load_models()

    for col in set(H10_FEATURES + H19_FEATURES):
        if col not in day:
            day[col] = np.nan
    p10 = h10_model.predict_proba(day[H10_FEATURES])[:, 1]
    p19 = h19_model.predict_proba(day[H19_FEATURES])[:, 1]
    probability = 0.5 * p10 + 0.5 * p19
    prediction = probability >= THRESHOLD

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{date}.predictions.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "prediction"])
        for name, pred in zip(day["name"].tolist(), prediction.tolist()):
            writer.writerow([name, "True" if pred else "False"])
    print(f"{date}: rows={len(day)} predicted_moves={int(prediction.sum())} threshold={THRESHOLD:.6f} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
