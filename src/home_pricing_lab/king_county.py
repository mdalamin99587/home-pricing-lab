"""Get and clean the King County home sales. THIS IS REAL DATA."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# What the models may use. Everything here is known before the sale.
NUMERIC_FEATURES = [
    "log_sqft_living",
    "log_sqft_lot",
    "log_sqft_living15",
    "log_sqft_lot15",
    "sqft_basement",
    "bedrooms",
    "bathrooms",
    "floors",
    "view",
    "condition",
    "grade",
    "age",
    "lat",
    "long",
]
SIMPLE_FEATURES = ["waterfront", "renovated", "day"]
LOCATION_FEATURE = "zipcode"
ALL_FEATURES = [*NUMERIC_FEATURES, *SIMPLE_FEATURES, LOCATION_FEATURE]


def fingerprint(path: Path) -> str:
    """SHA-256 of a file. If one byte changes, the fingerprint changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_sales(url: str, sha256: str, path: Path) -> Path:
    """Download the data once, and refuse a file that is not the expected one."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=60) as response:
            partial.write_bytes(response.read())
        partial.replace(path)
    found = fingerprint(path)
    if found != sha256:
        raise ValueError(f"{path} is not the expected file (fingerprint {found}). Delete it.")
    return path


def load_sales(path: Path) -> pd.DataFrame:
    """Read the file and turn the date text into a real date."""
    sales = pd.read_csv(path, dtype={"id": str})
    sales["date"] = pd.to_datetime(sales["date"].str[:8], format="%Y%m%d")
    return sales


def clean_sales(
    sales: pd.DataFrame, min_sqft_per_bedroom: float
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop records that cannot be right. Report how many each rule drops."""
    no_rooms = (sales["bedrooms"] == 0) | (sales["bathrooms"] == 0)
    sqft_per_bedroom = sales["sqft_living"] / sales["bedrooms"].clip(lower=1)
    too_many_rooms = ~no_rooms & (sqft_per_bedroom < min_sqft_per_bedroom)
    keep = ~(no_rooms | too_many_rooms)
    dropped = {
        "no bedroom or no bathroom": int(no_rooms.sum()),
        "too many bedrooms for the size": int(too_many_rooms.sum()),
    }
    # Sort by date so that "earlier" always means "higher up in the table".
    return sales[keep].sort_values(["date", "id"], ignore_index=True), dropped


def add_features(sales: pd.DataFrame) -> pd.DataFrame:
    """Add the log price (what we predict) and the features (what we predict from)."""
    out = sales.copy()
    out["log_price"] = np.log(out["price"])
    for name in ["sqft_living", "sqft_lot", "sqft_living15", "sqft_lot15"]:
        out[f"log_{name}"] = np.log(out[name])
    # A few homes were sold before they were finished. Their age is 0.
    out["age"] = (out["date"].dt.year - out["yr_built"]).clip(lower=0)
    # Count a renovation only if it happened by the year of the sale.
    out["renovated"] = out["yr_renovated"].between(1, out["date"].dt.year).astype(int)
    out["day"] = (out["date"] - out["date"].min()).dt.days
    return out


def split_by_date(
    sales: pd.DataFrame, calibration_start: str, test_start: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the future. A random split would let the model see the future."""
    first, second = pd.Timestamp(calibration_start), pd.Timestamp(test_start)
    if not first < second:
        raise ValueError("calibration_start must come before test_start")
    date = sales["date"]
    parts = sales[date < first], sales[(date >= first) & (date < second)], sales[date >= second]
    if any(part.empty for part in parts):
        raise ValueError("one of the three periods has no sales")
    return parts
