"""The calibration panel must preserve fixed-delivery return identity."""

from datetime import date
from math import isclose, isnan, log
from typing import Literal, cast

import polars as pl
import pytest

from py_gas_storage_valuation.prices.etl import (
    to_calibration_panel,
    to_numpy_training_data,
)


def _features(*quotes: tuple[date, int, int, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "trading_date": [day for day, _, _, _ in quotes],
            "maturity_year": [year for _, year, _, _ in quotes],
            "maturity_month": [month for _, _, month, _ in quotes],
            "months_to_delivery": [
                (year - day.year) * 12 + month - day.month
                for day, year, month, _ in quotes
            ],
            "settlement_price": [price for _, _, _, price in quotes],
        }
    )


def test_prices_and_returns_preserve_fixed_contract_across_tenor_roll():
    dec30 = date(2024, 12, 30)
    dec31 = date(2024, 12, 31)
    jan02 = date(2025, 1, 2)
    df = _features(
        (jan02, 2026, 1, 66.0),  # now tenor 12; yesterday tenor 13
        (dec30, 2026, 1, 50.0),
        (dec31, 2026, 1, 60.0),
        (dec31, 2025, 2, 40.0),
        (jan02, 2025, 2, 44.0),  # tenor 1, previously tenor 2
        (dec30, 2025, 3, 30.0),
        (jan02, 2025, 3, 33.0),  # no quote for this contract on Dec 31
    )

    prices = to_numpy_training_data(df, kind="prices")
    returns = to_numpy_training_data(df)

    assert prices.shape == returns.shape == (3, 12)
    assert isnan(prices[1, 11])  # tenor 12 did not exist on Dec 31
    assert prices[2, 11] == 66.0
    assert isclose(returns[2, 11], log(66.0 / 60.0))
    assert isclose(returns[2, 0], log(44.0 / 40.0))
    assert isnan(returns[2, 1])  # do not bridge a missing trading-day quote
    assert isnan(returns[0, 2])  # no previous trading date in the input


def test_calibration_features_align_with_dates_quotes_and_return_mask():
    dec31 = date(2024, 12, 31)
    jan02 = date(2025, 1, 2)
    df = _features(
        (jan02, 2025, 2, 44.0),
        (dec31, 2025, 2, 40.0),
        (jan02, 2025, 3, 33.0),
    )

    panel = to_calibration_panel(df)
    prices = to_calibration_panel(df, kind="prices")

    assert panel.trading_dates.tolist() == [dec31, jan02]
    assert panel.trading_month.tolist() == [12, 1]
    assert panel.tenors.tolist() == list(range(1, 13))
    assert panel.delivery_year[1, 0] == 2025
    assert panel.delivery_month[1, 0] == 2
    assert panel.days_to_delivery[1, 0] == 30
    assert panel.delivery_year[1, 11] == 2026
    assert panel.delivery_month[1, 11] == 1
    assert panel.days_to_delivery[1, 11] == 364

    assert panel.quote_mask[1, 0] and panel.valid_mask[1, 0]
    assert panel.quote_mask[1, 1] and not panel.valid_mask[1, 1]
    assert panel.quote_mask[0, 1] and not panel.valid_mask[0, 1]
    assert not panel.quote_mask[0, 0] and not panel.valid_mask[0, 0]
    assert prices.quote_mask[1, 1] and prices.valid_mask[1, 1]
    assert prices.values[1, 1] == 33.0
    assert not prices.quote_mask[0, 0] and isnan(prices.values[0, 0])


def test_duplicate_contract_quotes_are_rejected():
    df = _features(
        (date(2024, 12, 30), 2025, 1, 40.0),
        (date(2024, 12, 30), 2025, 1, 41.0),
    )
    with pytest.raises(ValueError, match="duplicate quote"):
        to_numpy_training_data(df, kind="prices")


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="kind must be"):
        to_numpy_training_data(
            _features(), kind=cast(Literal["prices", "returns"], "levels")
        )
