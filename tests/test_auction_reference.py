"""Check the auction's published inventory-dependent daily rights."""

import pytest

from main import auction_storage_kwargs
from py_gas_storage_valuation.data.storage import GasStorage


@pytest.mark.parametrize(
    ("inventory_fraction", "injection_fraction", "withdrawal_fraction"),
    [
        (0.035, 0.48, 0.40),
        (0.125, 0.72, 0.65),
        (0.25, 1.0, 0.65),
        (0.50, 1.0, 1.0),
        (0.89, 0.76, 0.50),
        (0.92, 0.61, 0.50),
        (0.98, 0.21, 0.50),
    ],
)
def test_auction_daily_limits_follow_annex_curve(
    inventory_fraction: float,
    injection_fraction: float,
    withdrawal_fraction: float,
):
    storage = GasStorage(**auction_storage_kwargs())
    assert storage.capacity == 250_000.0
    withdrawal, injection = storage._operating_rights.daily_limits(
        storage.capacity * inventory_fraction, storage.capacity
    )
    assert injection == pytest.approx(injection_fraction * 2_650)
    assert withdrawal == pytest.approx(withdrawal_fraction * 3_250)
