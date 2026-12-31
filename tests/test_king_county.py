"""Tests for getting and cleaning the real data. They run on made-up rows, with no internet."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from home_pricing_lab.king_county import (
    ALL_FEATURES,
    add_features,
    clean_sales,
    download_sales,
    fingerprint,
    load_sales,
    split_by_date,
)
from home_pricing_lab.step2 import load_settings

PROJECT = Path(__file__).resolve().parents[1]
REAL_FILE = PROJECT / "data" / "real" / "kc_house_data.csv"


def test_download_accepts_only_the_expected_file(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("id,price\n1,100\n", encoding="utf-8")
    target = tmp_path / "folder" / "copy.csv"
    assert download_sales(source.as_uri(), fingerprint(source), target).exists()
    target.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="not the expected file"):
        download_sales(source.as_uri(), fingerprint(source), target)


def test_dates_are_read_correctly(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text('id,date\n"0012","20141013T000000"\n', encoding="utf-8")
    sales = load_sales(path)
    assert sales["date"][0] == pd.Timestamp("2014-10-13")
    assert sales["id"][0] == "0012"  # the leading zeros are kept


def test_cleaning_rules_by_hand(fake_raw_sales):
    rows = fake_raw_sales.head(5).copy()
    rows["sqft_living"], rows["bedrooms"], rows["bathrooms"] = 2000, 3, 2
    rows.loc[0, "bedrooms"] = 0
    rows.loc[1, "bathrooms"] = 0
    rows.loc[2, ["bedrooms", "sqft_living"]] = [33, 1620]
    clean, dropped = clean_sales(rows, min_sqft_per_bedroom=100)
    assert dropped == {"no bedroom or no bathroom": 2, "too many bedrooms for the size": 1}
    assert len(clean) == 2
    assert clean["date"].is_monotonic_increasing


def test_features_by_hand(fake_raw_sales):
    rows = fake_raw_sales.head(3).copy()
    rows["date"] = pd.to_datetime(["2014-05-02", "2014-05-12", "2014-06-01"])
    rows["yr_built"] = [2004, 2015, 1950]
    rows["yr_renovated"] = [0, 0, 2015]
    out = add_features(rows)
    assert out["age"].tolist() == [10, 0, 64]  # a home built after the sale has age 0
    assert out["renovated"].tolist() == [0, 0, 0]  # renovated in 2015, after the 2014 sale
    assert out["day"].tolist() == [0, 10, 30]
    np.testing.assert_allclose(np.exp(out["log_price"]), rows["price"])


def test_the_price_is_not_a_feature():
    assert not [name for name in ALL_FEATURES if "price" in name]


def test_split_keeps_the_future_out_of_training(fake_raw_sales):
    train, calibration, test = split_by_date(fake_raw_sales, "2015-02-01", "2015-04-01")
    assert train["date"].max() < calibration["date"].min()
    assert calibration["date"].max() < test["date"].min()
    assert len(train) + len(calibration) + len(test) == len(fake_raw_sales)


def test_split_rejects_bad_dates(fake_raw_sales):
    with pytest.raises(ValueError, match="before"):
        split_by_date(fake_raw_sales, "2015-04-01", "2015-02-01")
    with pytest.raises(ValueError, match="no sales"):
        split_by_date(fake_raw_sales, "2015-02-01", "2020-01-01")


@pytest.mark.skipif(not REAL_FILE.exists(), reason="run scripts/run_step2.py first")
def test_real_file():
    data = load_settings(PROJECT / "config" / "value_model.yaml")["data"]
    assert fingerprint(REAL_FILE) == data["sha256"]
    raw = load_sales(REAL_FILE)
    clean, dropped = clean_sales(raw, data["min_sqft_per_bedroom"])
    assert len(raw) == 21_613
    assert sum(dropped.values()) == len(raw) - len(clean) == 17
    assert raw["date"].min() == pd.Timestamp("2014-05-02")
    assert raw["date"].max() == pd.Timestamp("2015-05-27")
    assert add_features(clean)[ALL_FEATURES].notna().all().all()
