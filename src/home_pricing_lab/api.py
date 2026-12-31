"""A small web service that recommends a list price.

    uvicorn home_pricing_lab.api:app

Then open http://127.0.0.1:8000/docs to try it in the browser.

The demand model behind it was fitted on SIMULATED data. Every answer says so.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from home_pricing_lab import __version__
from home_pricing_lab.config import load_config
from home_pricing_lab.demand import DemandModel
from home_pricing_lab.optimizer import (
    Home,
    OptimizerSettings,
    load_optimizer_settings,
    recommend,
)
from home_pricing_lab.reports import load_demand_model, setup_logging

logger = logging.getLogger(__name__)
WARNING = "Demo only. The demand model was fitted on simulated data, not on real homes."


class PriceRequest(BaseModel):
    """What we need to know about the home."""

    model_config = ConfigDict(
        extra="forbid",  # a misspelled field is an error, not a silent default
        json_schema_extra={
            "example": {
                "predicted_value": 400000,
                "zone": "East",
                "sqft": 1800,
                "list_week": 16,
                "analyst_price": 420000,
                "analyst_id": 3,
            }
        },
    )

    predicted_value: float = Field(gt=10_000, lt=20_000_000, description="Dollars")
    zone: str = Field(description="Center, North, East, South or Outer")
    sqft: float = Field(gt=200, lt=20_000)
    list_week: int = Field(ge=0, le=51, description="Calendar week of the listing")
    analyst_price: float | None = Field(
        default=None, gt=10_000, lt=20_000_000, description="Price an analyst proposes, if any"
    )
    analyst_id: int | None = Field(default=None, ge=0, description="Who proposed it, if known")


class PriceResponse(BaseModel):
    recommended_list_price: int
    weekly_prices: list[int] = Field(description="Price in each week while the home is unsold")
    best_guess_of_value: int
    expected_profit: int
    profit_risk: int = Field(description="Standard deviation of profit")
    expected_weeks_on_market: float
    chance_sold_within_4_weeks: float
    chance_sold_within_max_weeks: float
    warning: str = WARNING


@dataclass(frozen=True)
class Service:
    model: DemandModel
    settings: OptimizerSettings


def project_folder() -> Path:
    """Where config/ and models/ are. Docker sets HOME_PRICING_LAB_ROOT."""
    default = Path(__file__).resolve().parents[2]
    return Path(os.environ.get("HOME_PRICING_LAB_ROOT", default))


def load_service(root: Path) -> Service:
    holding = load_config(root / "config" / "simulation.yaml").holding_cost
    return Service(
        model=load_demand_model(root / "models" / "demand_model.json"),
        settings=load_optimizer_settings(root / "config" / "optimizer.yaml", holding),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    app.state.service = load_service(project_folder())
    logger.info("model loaded, elasticity %.2f", app.state.service.model.elasticity)
    yield


app = FastAPI(title="home-pricing-lab", version=__version__, description=WARNING, lifespan=lifespan)


@app.middleware("http")
async def log_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    start = time.perf_counter()
    response = await call_next(request)
    milliseconds = 1000 * (time.perf_counter() - start)
    logger.info(
        "%s %s -> %d in %.0f ms",
        request.method,
        request.url.path,
        response.status_code,
        milliseconds,
    )
    return response


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/recommend-price")
def recommend_price(body: PriceRequest, request: Request) -> PriceResponse:
    service: Service = request.app.state.service
    if body.zone not in service.model.zone_effects:
        zones = ", ".join(sorted(service.model.zone_effects))
        raise HTTPException(422, f"Unknown zone '{body.zone}'. Use one of: {zones}.")
    if body.analyst_id is not None and body.analyst_id not in service.model.analyst_styles:
        raise HTTPException(422, f"Unknown analyst_id {body.analyst_id}.")
    home = Home(
        predicted_value=body.predicted_value,
        zone=body.zone,
        sqft=body.sqft,
        list_week=body.list_week,
        analyst_price=body.analyst_price,
        analyst_id=body.analyst_id,
    )
    answer = recommend(home, service.model, service.settings)
    prices = [round(float(price)) for price in answer.list_prices]
    return PriceResponse(
        recommended_list_price=prices[0],
        weekly_prices=prices,
        best_guess_of_value=round(answer.best_guess_of_value),
        expected_profit=round(answer.expected_profit),
        profit_risk=round(answer.profit_risk),
        expected_weeks_on_market=round(answer.expected_weeks, 1),
        chance_sold_within_4_weeks=round(answer.sold_within_4_weeks, 3),
        chance_sold_within_max_weeks=round(answer.sold_within_max_weeks, 3),
    )
