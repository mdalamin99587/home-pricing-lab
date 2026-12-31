"""Step 2: build the home value models on real King County sales.

Run from the project folder:
    python scripts/run_step2.py
"""

from __future__ import annotations

import json
from pathlib import Path

from home_pricing_lab.king_county import add_features, clean_sales, download_sales, load_sales
from home_pricing_lab.plots import plot_step2
from home_pricing_lab.step2 import load_settings, run_step2, weekly_errors

PROJECT = Path(__file__).resolve().parents[1]


def main() -> None:
    settings = load_settings(PROJECT / "config" / "value_model.yaml")
    data = settings["data"]
    path = download_sales(
        data["url"], data["sha256"], PROJECT / "data" / "real" / "kc_house_data.csv"
    )
    raw = load_sales(path)
    clean, dropped = clean_sales(raw, data["min_sqft_per_bedroom"])
    print("REAL DATA: King County, WA home sales, May 2014 to May 2015")
    print(f"Sales in the file: {len(raw):,}. After cleaning: {len(clean):,}. Dropped: {dropped}")
    print("Training the models. This takes a few minutes.\n")

    results = run_step2(add_features(clean), settings)
    weekly = weekly_errors(results.test_predictions, settings["seed"])

    folder = PROJECT / "results" / "step2"
    folder.mkdir(parents=True, exist_ok=True)
    tables = {
        "tuning": results.tuning,
        "accuracy": results.accuracy,
        "coverage": results.coverage,
        "coverage_by_price": results.coverage_by_price,
        "weekly_errors": weekly,
    }
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False, float_format="%.6f")
    record = {
        "label": "REAL DATA. King County home sales, May 2014 to May 2015.",
        "sales_in_file": len(raw),
        "dropped": dropped,
        "sizes": results.sizes,
        "chosen": results.chosen,
        "boosting_minus_ridge_median_abs_pct_error": results.boosting_minus_ridge,
    }
    (folder / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    plot_step2(weekly, results.coverage, folder / "intervals.png")

    print("Sales in each period:", results.sizes)
    print("Chosen by cross-validation:", results.chosen["winner"])
    print("\nAccuracy on the test period (April and May 2015)")
    print(results.accuracy.round(3).to_string(index=False))
    gap = results.boosting_minus_ridge
    print(
        "\nBoosting minus ridge, median absolute error: "
        f"{gap['difference']:.4f} (95% interval {gap['low']:.4f} to {gap['high']:.4f})"
    )
    print("\nPrediction intervals: promised and actual coverage")
    print(results.coverage.round(3).to_string(index=False))
    print("\nCoverage of the 90% interval by predicted price (weekly refresh)")
    print(results.coverage_by_price.round(3).to_string(index=False))
    print(f"\nSaved to: {folder}")


if __name__ == "__main__":
    main()
