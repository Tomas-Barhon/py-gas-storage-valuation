from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from py_gas_storage_valuation.prices.base_price_simulator import (
    BaseForwardSimulator,
)
from py_gas_storage_valuation.prices.etl import to_calibration_panel

N_MONTHS = 12
TRADING_DAYS_PER_MONTH = 21

parser = ArgumentParser(description="Calibrate a forward-price model.")
parser.add_argument(
    "--historical_data_path",
    type=str,
    required=True,
    help="Path to the historical data file.",
)
parser.add_argument(
    "--model",
    type=str,
    default="two_factor",
    help="Model type to calibrate.",
)
parser.add_argument(
    "--output_path",
    type=Path,
    default=Path("configs/forward_model_params.yaml"),
    help="Where to save the calibrated model parameters.",
)


def _plain_parameters(value: Any) -> Any:
    """Convert NumPy calibration results to basic YAML values."""
    if isinstance(value, np.ndarray):
        return _plain_parameters(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain_parameters(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_parameters(item) for item in value]
    return value


def _fit_two_factors(
    observations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean and two covariance factors of a 12-column panel."""
    if observations.ndim != 2 or observations.shape[1] != N_MONTHS:
        raise ValueError("Calibration observations must have 12 columns.")
    complete = observations[np.isfinite(observations).all(axis=1)]
    if len(complete) < 3:
        raise ValueError("At least three complete curves are required.")

    mean = complete.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(complete, rowvar=False))
    leading = np.argsort(eigenvalues)[-2:][::-1]
    loadings = eigenvectors[:, leading] * np.sqrt(
        np.maximum(eigenvalues[leading], 0.0)
    )
    return mean, loadings


def _decision_gaps(
    prices: np.ndarray, trading_dates: np.ndarray | None
) -> np.ndarray:
    """Observed exchange trading days between monthly front-contract closes."""
    if trading_dates is None:
        return np.full(N_MONTHS - 1, TRADING_DAYS_PER_MONTH, dtype=int)

    last_front_quote: dict[int, int] = {}
    for row in np.flatnonzero(np.isfinite(prices[:, 0])):
        calendar_month = int(
            trading_dates[row].astype("datetime64[M]").astype(int)
        )
        last_front_quote[calendar_month] = int(row)

    by_start_month: list[list[int]] = [[] for _ in range(N_MONTHS - 1)]
    for calendar_month, row in last_front_quote.items():
        next_row = last_front_quote.get(calendar_month + 1)
        # March -> April is the first step of an April-start storage year.
        month_index = (calendar_month - 2) % 12
        if next_row is not None and month_index < N_MONTHS - 1:
            by_start_month[month_index].append(next_row - row)

    all_gaps = [gap for group in by_start_month for gap in group]
    default_gap = (
        int(np.rint(np.median(all_gaps)))
        if all_gaps
        else TRADING_DAYS_PER_MONTH
    )
    return np.array(
        [
            int(np.rint(np.median(group))) if group else default_gap
            for group in by_start_month
        ],
        dtype=int,
    )


class TwoFactorBaseModel(BaseForwardSimulator):
    """Gaussian April-start price curves and two-factor daily log returns.

    A path has shape (12, 12, 2): decision month, fixed delivery month,
    and previous-close observation / decision-day settlement, respectively.
    Expired delivery columns are zero placeholders.
    """

    def __init__(self, seed: int | None = None):
        self.params: dict | None = None
        self._rng = np.random.default_rng(seed)

    def batch_simulate_forward(self, n_paths: int) -> np.ndarray:
        if n_paths < 0:
            raise ValueError("n_paths must be nonnegative.")
        if not self.params:
            raise ValueError("Model parameters are not calibrated.")

        initial_mean = np.asarray(
            self.params["initial_mean"], dtype=np.float64
        )
        initial_loadings = np.asarray(
            self.params["initial_loadings"], dtype=np.float64
        )
        daily_mean = np.asarray(
            self.params["daily_log_mean"], dtype=np.float64
        )
        daily_loadings = np.asarray(
            self.params["daily_loadings"], dtype=np.float64
        )
        decision_gaps = np.asarray(self.params["decision_gaps"], dtype=int)

        initial_prices = (
            initial_mean
            + self._rng.standard_normal((n_paths, 2)) @ initial_loadings.T
        )
        invalid = (initial_prices <= 0).any(axis=1)
        while invalid.any():
            initial_prices[invalid] = (
                initial_mean
                + self._rng.standard_normal((invalid.sum(), 2))
                @ initial_loadings.T
            )
            invalid = (initial_prices <= 0).any(axis=1)
        log_prices = np.log(initial_prices)
        paths = np.zeros((n_paths, N_MONTHS, N_MONTHS, 2), dtype=np.float32)

        for month in range(N_MONTHS):
            # The prior curve is observed just before the first decision.
            # Later decisions follow the preceding month's settlement: the
            # expiring contract drops out and the remaining tenors decrease.
            if month:
                for _ in range(decision_gaps[month - 1] - 1):
                    self._daily_step(
                        log_prices, month, daily_mean, daily_loadings
                    )

            paths[:, month, month:, 0] = np.exp(log_prices[:, month:])
            self._daily_step(log_prices, month, daily_mean, daily_loadings)
            paths[:, month, month:, 1] = np.exp(log_prices[:, month:])

        return paths

    def _daily_step(
        self,
        log_prices: np.ndarray,
        month: int,
        daily_mean: np.ndarray,
        daily_loadings: np.ndarray,
    ) -> None:
        shocks = self._rng.standard_normal((len(log_prices), 2))
        # Column m is always the same delivery contract. Its tenor changes
        # only when the previous delivery month expires, with no price jump.
        log_prices[:, month:] += (
            daily_mean[: N_MONTHS - month]
            + shocks @ daily_loadings[: N_MONTHS - month].T
        )

    def calibrate(
        self,
        historical_data: np.ndarray,
        *,
        price_levels: np.ndarray | None = None,
        trading_months: np.ndarray | None = None,
        trading_dates: np.ndarray | None = None,
    ) -> None:
        """Fit the March price-level prior and daily log-return factors."""
        if price_levels is None or trading_months is None:
            raise ValueError("Price levels and trading months are required.")
        if (
            price_levels.shape != historical_data.shape
            or trading_months.shape != (len(price_levels),)
            or (
                trading_dates is not None
                and trading_dates.shape != (len(price_levels),)
            )
        ):
            raise ValueError("Prices, returns and trading months must align.")

        march_rows = np.flatnonzero(
            (trading_months == 3) & np.isfinite(price_levels).all(axis=1)
        )
        if trading_dates is not None and len(march_rows):
            # Use late-March quotes to approximate the prior close immediately
            # before April's first-delivery contract is committed.
            march_years = trading_dates[march_rows].astype("datetime64[Y]")
            march_rows = np.concatenate(
                [
                    march_rows[march_years == year][-10:]
                    for year in np.unique(march_years)
                ]
            )
        complete_march = price_levels[march_rows]
        if len(complete_march) < 3 or np.any(complete_march <= 0):
            raise ValueError(
                "At least three complete, positive March curves are required."
            )

        initial_mean, initial_loadings = _fit_two_factors(complete_march)
        daily_mean, daily_loadings = _fit_two_factors(historical_data)
        self.params = {
            "initial_mean": initial_mean,
            "initial_loadings": initial_loadings,
            "daily_log_mean": daily_mean,
            "daily_loadings": daily_loadings,
            "decision_gaps": _decision_gaps(price_levels, trading_dates),
        }

    @classmethod
    def from_calibrated_parameters(
        cls, params: dict, *, seed: int | None = None
    ) -> "TwoFactorBaseModel":
        if not isinstance(params, dict) or not params:
            raise ValueError("Model parameters are not calibrated.")
        instance = cls(seed=seed)
        instance.params = params
        return instance

    def to_calibrated_parameters(self) -> dict:
        if not self.params:
            raise ValueError("Model parameters are not calibrated.")
        return _plain_parameters(self.params)


def main(argv: list[str] | None = None) -> None:
    """Run the model calibration and save the parameters."""
    args = parser.parse_args(argv)
    historical_data_path = args.historical_data_path
    model_type = args.model

    df = pl.read_parquet(historical_data_path)
    returns = to_calibration_panel(df)
    prices = to_calibration_panel(df, kind="prices")

    match model_type:
        case "two_factor":
            model = TwoFactorBaseModel()
        case _:
            raise ValueError(f"Unknown model type: {model_type}")

    model.calibrate(
        returns.values,
        price_levels=prices.values,
        trading_months=prices.trading_month,
        trading_dates=prices.trading_dates,
    )
    parameters = model.to_calibrated_parameters()
    config = {"model": model_type, "parameters": parameters}
    args.output_path.write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
