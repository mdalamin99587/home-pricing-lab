"""Tests for the web service."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from home_pricing_lab.api import app, load_service
from home_pricing_lab.optimizer import Home, recommend

PROJECT = Path(__file__).resolve().parents[1]
HOME = {"predicted_value": 400000, "zone": "East", "sqft": 1800, "list_week": 16}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as running:
        yield running


def test_health(client):
    answer = client.get("/health")
    assert answer.status_code == 200
    assert answer.json()["status"] == "ok"


def test_recommended_price(client):
    answer = client.post("/recommend-price", json=HOME)
    assert answer.status_code == 200
    body = answer.json()
    prices = body["weekly_prices"]
    assert body["recommended_list_price"] == prices[0]
    assert 0.9 * 400000 < prices[0] < 1.3 * 400000
    assert prices == sorted(prices, reverse=True)
    assert 0 < body["chance_sold_within_4_weeks"] < body["chance_sold_within_max_weeks"] <= 1
    assert "simulated" in body["warning"]


def test_api_gives_the_same_answer_as_the_package(client):
    service = load_service(PROJECT)
    direct = recommend(Home(400000, "East", 1800, 16, 430000, 3), service.model, service.settings)
    body = client.post(
        "/recommend-price", json={**HOME, "analyst_price": 430000, "analyst_id": 3}
    ).json()
    assert body["recommended_list_price"] == round(direct.list_prices[0])
    assert body["expected_profit"] == round(direct.expected_profit)


def test_a_higher_analyst_price_moves_the_answer(client):
    low = client.post("/recommend-price", json={**HOME, "analyst_price": 390000}).json()
    high = client.post("/recommend-price", json={**HOME, "analyst_price": 440000}).json()
    assert high["recommended_list_price"] > low["recommended_list_price"]


@pytest.mark.parametrize(
    "change",
    [
        {"zone": "Moon"},
        {"sqft": -5},
        {"list_week": 60},
        {"predicted_value": "abc"},
        {"analyst_id": 9999},
        {"typo_field": 1},
    ],
)
def test_bad_requests_get_a_clear_error(client, change):
    answer = client.post("/recommend-price", json={**HOME, **change})
    assert answer.status_code == 422
    assert answer.json()["detail"]


def test_missing_field(client):
    assert client.post("/recommend-price", json={"zone": "East"}).status_code == 422
