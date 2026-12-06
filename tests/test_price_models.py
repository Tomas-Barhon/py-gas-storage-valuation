"""Calibrated model parameters are the only contents of the YAML artifact."""

from datetime import date

import numpy as np
import polars as pl
import pytest
import yaml

from py_gas_storage_valuation.prices.models import (
    TwoFactorBaseModel,
    main,
)


def _historical_data(tmp_path):
    path = tmp_path / "historical.parquet"
    pl.DataFrame(
        {
            "trading_date": [date(2024, 12, 30), date(2024, 12, 31)],
            "maturity_year": [2025, 2025],
            "maturity_month": [1, 1],
            "months_to_delivery": [1, 1],
            "settlement_price": [40.0, 44.0],
        }
    ).write_parquet(path)
    return path


def test_calibration_cli_writes_model_and_dynamic_parameters(
    tmp_path, monkeypatch
):
    def fit(self, historical_data, **kwargs):
        assert historical_data.shape == (2, 12)
        assert kwargs["price_levels"].shape == (2, 12)
        assert kwargs["trading_dates"].shape == (2,)
        self.params = {
            "factors": {
                "loadings": np.array([[0.1, 0.2]]),
                "persistence": np.float64(0.9),
            }
        }

    monkeypatch.setattr(TwoFactorBaseModel, "calibrate", fit)
    output = tmp_path / "params.yaml"
    main(
        [
            "--historical_data_path",
            str(_historical_data(tmp_path)),
            "--output_path",
            str(output),
        ]
    )

    config = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert config == {
        "model": "two_factor",
        "parameters": {
            "factors": {"loadings": [[0.1, 0.2]], "persistence": 0.9}
        },
    }
    restored = TwoFactorBaseModel.from_calibrated_parameters(
        config["parameters"]
    )
    assert restored.to_calibrated_parameters() == config["parameters"]


def test_incomplete_calibration_does_not_replace_config(tmp_path):
    output = tmp_path / "params.yaml"
    output.write_text("model: two_factor\nparameters: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="complete.*March"):
        main(
            [
                "--historical_data_path",
                str(_historical_data(tmp_path)),
                "--output_path",
                str(output),
            ]
        )

    assert output.read_text(encoding="utf-8") == (
        "model: two_factor\nparameters: {}\n"
    )
    with pytest.raises(ValueError, match="not calibrated"):
        TwoFactorBaseModel.from_calibrated_parameters({})


def test_two_factor_model_draws_random_april_curves_and_paired_prices():
    rng = np.random.default_rng(42)
    factors = rng.standard_normal((100, 2))
    tenor = np.arange(12)
    prices = np.exp(
        np.log(35 + tenor)[None, :]
        + factors @ np.stack([0.15 + tenor * 0.01, 0.1 - tenor * 0.01])
    )
    daily_returns = 0.0001 + factors @ np.stack(
        [0.015 - tenor * 0.0005, tenor * 0.001]
    )
    model = TwoFactorBaseModel(seed=123)
    model.calibrate(
        daily_returns,
        price_levels=prices,
        trading_months=np.full(100, 3),
    )
    np.testing.assert_allclose(
        model.to_calibrated_parameters()["initial_mean"], prices.mean(axis=0)
    )

    paths = model.batch_simulate_forward(32)
    assert paths.shape == (32, 12, 12, 2)
    assert np.isfinite(paths).all()
    assert (paths[:, 0, :, :] > 0).all()
    assert np.std(paths[:, 0, 0, 0]) > 0
    for month in range(12):
        assert (paths[:, month, :month, :] == 0).all()
        assert (paths[:, month, month:, :] > 0).all()
    assert not np.array_equal(paths[:, 0, :, 0], paths[:, 0, :, 1])

    restored = TwoFactorBaseModel.from_calibrated_parameters(
        model.to_calibrated_parameters()
    )
    assert restored.batch_simulate_forward(2).shape == (2, 12, 12, 2)


def test_decision_gaps_count_trading_rows_between_last_front_quotes():
    dates = np.array(
        [
            "2024-03-25",
            "2024-03-26",
            "2024-03-27",
            "2024-04-02",
            "2024-04-03",
        ],
        dtype="datetime64[D]",
    )
    model = TwoFactorBaseModel(seed=3)
    model.calibrate(
        np.arange(60, dtype=float).reshape(5, 12) * 0.001,
        price_levels=np.broadcast_to(
            30.0 + np.arange(12, dtype=float), (5, 12)
        ).copy(),
        trading_months=np.array([3, 3, 3, 4, 4]),
        trading_dates=dates,
    )
    assert model.to_calibrated_parameters()["decision_gaps"][0] == 2


def test_fixed_delivery_price_continues_across_month_roll():
    model = TwoFactorBaseModel.from_calibrated_parameters(
        {
            "initial_mean": [40.0] * 12,
            "initial_loadings": [[0.0, 0.0]] * 12,
            "daily_log_mean": [0.1, 0.2] + [0.0] * 10,
            "daily_loadings": [[0.0, 0.0]] * 12,
            "decision_gaps": [2] + [1] * 10,
        }
    )
    path = model.batch_simulate_forward(1)[0]
    assert path[0, 1, 0] == pytest.approx(40.0)
    assert path[0, 1, 1] == pytest.approx(40.0 * np.exp(0.2))
    assert path[1, 1, 0] == pytest.approx(40.0 * np.exp(0.2 + 0.1))
    assert path[1, 1, 1] == pytest.approx(40.0 * np.exp(0.2 + 0.2))


def test_uncalibrated_model_cannot_simulate():
    with pytest.raises(ValueError, match="not calibrated"):
        TwoFactorBaseModel().batch_simulate_forward(1)


def test_restored_parameters_can_reproduce_seeded_paths():
    params = {
        "initial_mean": [40.0] * 12,
        "initial_loadings": [[0.1, 0.2]] * 12,
        "daily_log_mean": [0.0] * 12,
        "daily_loadings": [[0.01, 0.02]] * 12,
        "decision_gaps": [2] * 11,
    }
    first = TwoFactorBaseModel.from_calibrated_parameters(params, seed=42)
    second = TwoFactorBaseModel.from_calibrated_parameters(params, seed=42)
    np.testing.assert_array_equal(
        first.batch_simulate_forward(3), second.batch_simulate_forward(3)
    )
