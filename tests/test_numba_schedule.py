"""The compiled decoder must preserve the Python interval oracle."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from main import auction_storage_kwargs
from py_gas_storage_valuation.agents.rolling_intrinsic import (
    RollingIntrinsicAgent,
    _monthly_grid_transitions,
)
from py_gas_storage_valuation.data.storage import (
    GasStorage,
    StorageOperatingRights,
)
from py_gas_storage_valuation.envs._numba_schedule import _project
from py_gas_storage_valuation.envs.feasible_schedule import (
    DecoderBackend,
    FeasibleSchedule,
)
from py_gas_storage_valuation.envs.gas_storage_env import GasStorageEnv
from py_gas_storage_valuation.prices.price_buffer import ForwardCurvePathBuffer


def _storage() -> GasStorage:
    return GasStorage(**auction_storage_kwargs())


@pytest.mark.parametrize("calendar", [(1,), (2, 4), (30, 31, 28, 31)])
def test_backward_sets_and_monthly_intervals_match_python(calendar):
    storage = _storage()
    reference = FeasibleSchedule.precompute_reachable_inventories(
        storage, calendar, backend="python"
    )
    compiled = FeasibleSchedule.precompute_reachable_inventories(
        storage, calendar, backend="numba"
    )
    assert compiled == reference
    assert (
        FeasibleSchedule.precompute_reachable_inventories(
            storage, calendar, backend="numba"
        )
        is compiled
    )

    bins = FeasibleSchedule._directional_bins(
        storage.capacity, FeasibleSchedule._configuration(storage)
    )
    thresholds = (
        np.array([0.07, 0.12, 0.18, 0.31, 0.81, 0.86, 0.9, 0.95])
        * storage.capacity
    )
    around = [0.0, storage.capacity]
    for boundary in thresholds:
        around.extend(
            [
                np.nextafter(boundary, -np.inf),
                boundary,
                np.nextafter(boundary, np.inf),
            ]
        )
    around.extend(np.random.default_rng(42).uniform(0, 250_000, 32))
    for days in set(calendar):
        for inventory in around:
            directions_python = {}
            directions_numba = {}
            result_python = FeasibleSchedule._monthly_reachable_intervals(
                float(inventory),
                capacity=storage.capacity,
                injection_bins=bins[0],
                withdrawal_bins=bins[1],
                days=days,
                directions=directions_python,
                backend="python",
            )
            result_numba = FeasibleSchedule._monthly_reachable_intervals(
                float(inventory),
                capacity=storage.capacity,
                injection_bins=bins[0],
                withdrawal_bins=bins[1],
                days=days,
                directions=directions_numba,
                backend="numba",
            )
            assert result_numba == result_python
            assert directions_numba == directions_python


def test_disconnected_backward_sets_and_one_ulp_rights_boundary_match():
    rights = StorageOperatingRights(
        0.0,
        100.0,
        np.array([1.0]),
        np.array([0.5, 1.0]),
        np.array([0.0]),
        np.array([0.25, 0.5]),
    )
    storage = GasStorage(100.0, rights)
    expected = (((0.0, 25.0), (50.0, 50.0)), ((0.0, 0.0),))
    assert (
        FeasibleSchedule.precompute_reachable_inventories(
            storage, (1,), backend="numba"
        )
        == expected
    )

    capacity = 941774.3846991474
    threshold = 0.6320182474041497
    storage = GasStorage(
        capacity,
        StorageOperatingRights(
            0.0,
            capacity,
            np.array([1.0]),
            np.array([threshold, 1.0]),
            np.array([0.0]),
            np.array([0.0, 1.0]),
        ),
    )
    before = FeasibleSchedule.precompute_reachable_inventories(
        storage, (1,), backend="python"
    )
    after = FeasibleSchedule.precompute_reachable_inventories(
        storage, (1,), backend="numba"
    )
    assert before == after
    boundary = threshold * capacity
    assert not any(low <= boundary <= high for low, high in after[0])
    first_fast = np.nextafter(boundary, np.inf)
    assert any(low <= first_fast <= high for low, high in after[0])


def test_full_decode_and_dashboard_diagnostics_match_across_random_actions():
    storage = _storage()
    reachable_python = FeasibleSchedule.precompute_reachable_inventories(
        storage, backend="python"
    )
    reachable_numba = FeasibleSchedule.precompute_reachable_inventories(
        storage, backend="numba"
    )
    assert reachable_python == reachable_numba
    rng = np.random.default_rng(999)
    inventory = 0.0
    for current_step in range(12):
        selected_flow = 0.0
        for _ in range(12):
            action = rng.uniform(-1, 1, 12).astype(np.float32)
            storage._current_inventory = inventory
            python = FeasibleSchedule.from_action(
                action,
                storage=storage,
                current_step=current_step,
                reachable_inventories=reachable_python,
                diagnostics=True,
                backend="python",
            )
            numba = FeasibleSchedule.from_action(
                action,
                storage=storage,
                current_step=current_step,
                reachable_inventories=reachable_numba,
                diagnostics=True,
                backend="numba",
            )
            np.testing.assert_array_equal(numba.flows, python.flows)
            assert numba.decision == python.decision
            selected_flow = float(python.flows[current_step])
        inventory += selected_flow
    assert inventory == pytest.approx(0.0)


def test_random_stepped_rights_preserve_exact_interval_endpoints_and_flows():
    rng = np.random.default_rng(128)
    for _ in range(32):
        capacity = float(rng.uniform(51, 941775))
        injection_edge = float(rng.uniform(0.1, 0.9))
        withdrawal_edge = float(rng.uniform(0.1, 0.9))
        rights = StorageOperatingRights(
            max_injection_mwh_per_day=float(rng.uniform(0, capacity / 3)),
            max_withdrawal_mwh_per_day=float(rng.uniform(0, capacity / 3)),
            injection_bin_upper_thresholds=np.array([injection_edge, 1.0]),
            withdrawal_bin_upper_thresholds=np.array([withdrawal_edge, 1.0]),
            injection_rates=rng.uniform(0, 1, 2),
            withdrawal_rates=rng.uniform(0, 1, 2),
        )
        storage = GasStorage(capacity, rights)
        calendar = (2, 4, 3)
        reachable_python = FeasibleSchedule.precompute_reachable_inventories(
            storage, calendar, backend="python"
        )
        reachable_numba = FeasibleSchedule.precompute_reachable_inventories(
            storage, calendar, backend="numba"
        )
        assert reachable_numba == reachable_python
        bins = FeasibleSchedule._directional_bins(
            capacity, FeasibleSchedule._configuration(storage)
        )
        for inventory in (0.0, capacity, injection_edge * capacity):
            for value in (
                np.nextafter(inventory, -np.inf),
                inventory,
                np.nextafter(inventory, np.inf),
            ):
                if 0 <= value <= capacity:
                    assert FeasibleSchedule._monthly_reachable_intervals(
                        float(value),
                        capacity=capacity,
                        injection_bins=bins[0],
                        withdrawal_bins=bins[1],
                        days=4,
                        backend="numba",
                    ) == FeasibleSchedule._monthly_reachable_intervals(
                        float(value),
                        capacity=capacity,
                        injection_bins=bins[0],
                        withdrawal_bins=bins[1],
                        days=4,
                        backend="python",
                    )
        for _ in range(3):
            action = rng.uniform(-1, 1, 3).astype(np.float32)
            try:
                expected = FeasibleSchedule.from_action(
                    action,
                    storage=storage,
                    current_step=0,
                    reachable_inventories=reachable_python,
                    days_per_month=calendar,
                    backend="python",
                )
            except ValueError as error:
                with pytest.raises(ValueError, match=str(error)):
                    FeasibleSchedule.from_action(
                        action,
                        storage=storage,
                        current_step=0,
                        reachable_inventories=reachable_numba,
                        days_per_month=calendar,
                        backend="numba",
                    )
                continue
            actual = FeasibleSchedule.from_action(
                action,
                storage=storage,
                current_step=0,
                reachable_inventories=reachable_numba,
                days_per_month=calendar,
                backend="numba",
            )
            np.testing.assert_array_equal(actual.flows, expected.flows)


def test_rolling_intrinsic_grid_and_actions_match():
    storage = _storage()
    rights = FeasibleSchedule._configuration(storage)
    for days in (28, 30, 31):
        python = _monthly_grid_transitions(
            storage.capacity, rights, days, 101, "python"
        )
        numba = _monthly_grid_transitions(
            storage.capacity, rights, days, 101, "numba"
        )
        np.testing.assert_array_equal(numba, python)
        assert not numba.flags.writeable

    quotes = np.linspace(40, 80, 12, dtype=np.float32)
    observation = np.r_[0.0, 1.0, 0.0, 0.0, quotes, np.zeros(12)].astype(
        np.float32
    )
    python_agent = RollingIntrinsicAgent(
        _storage(), grid_points=101, decoder_backend="python"
    )
    numba_agent = RollingIntrinsicAgent(
        _storage(), grid_points=101, decoder_backend="numba"
    )
    np.testing.assert_array_equal(
        numba_agent.predict(observation)[0],
        python_agent.predict(observation)[0],
    )


class _OnePath:
    def __init__(self, path: np.ndarray):
        self.path = path

    def get_path(self) -> np.ndarray:
        return self.path.copy()


def test_identical_price_path_and_actions_give_identical_episodes():
    path = np.zeros((12, 12, 2), dtype=np.float32)
    for month in range(12):
        path[month, month:, 0] = 45 + month
        path[month, month:, 1] = 46 + month
    envs = [
        GasStorageEnv(
            _storage(),
            cast(ForwardCurvePathBuffer, _OnePath(path)),
            decoder_backend=backend,
        )
        for backend in ("python", "numba")
    ]
    try:
        for env in envs:
            env.reset()
        rng = np.random.default_rng(41)
        for _ in range(12):
            action = rng.uniform(-1, 1, 12).astype(np.float32)
            results = [env.step(action) for env in envs]
            np.testing.assert_array_equal(results[0][0], results[1][0])
            assert results[0][1:4] == results[1][1:4]
            for name in ("phys_cf", "costs", "futures_pnl"):
                assert results[0][4][name] == results[1][4][name]
            np.testing.assert_array_equal(
                results[0][4]["schedule"], results[1][4]["schedule"]
            )
    finally:
        for env in envs:
            env.close()


def test_backend_choice_is_validated():
    with pytest.raises(ValueError, match="backend"):
        GasStorageEnv(
            _storage(),
            cast(ForwardCurvePathBuffer, _OnePath(np.zeros((12, 12)))),
            decoder_backend=cast(DecoderBackend, "invalid"),
        )


@pytest.mark.parametrize("requested,selected", [(40.0, 50.0), (35.0, 20.0)])
def test_projection_tie_and_gap_match_python(requested, selected):
    attainable = ((10.0, 80.0),)
    reachable = ((0.0, 20.0), (50.0, 70.0))
    assert (
        FeasibleSchedule._project_inventory(requested, attainable, reachable)
        == _project(requested, np.asarray(attainable), np.asarray(reachable))
        == selected
    )
    with pytest.raises(ValueError, match="No terminal-feasible"):
        _project(
            40.0,
            np.asarray(((30.0, 45.0),)),
            np.asarray(reachable),
        )


def test_human_trace_diagnostics_are_identical_for_both_backends():
    pytest.importorskip("dash", reason="install the render extra")
    pytest.importorskip("plotly", reason="install the render extra")
    path = np.zeros((12, 12, 2), dtype=np.float32)
    for month in range(12):
        path[month, month:, :] = 52.0 + month
    envs = [
        GasStorageEnv(
            _storage(),
            cast(ForwardCurvePathBuffer, _OnePath(path)),
            render_mode="human",
            decoder_backend=backend,
        )
        for backend in ("python", "numba")
    ]
    try:
        action = np.array([1.0, -0.5] + [0.0] * 10, dtype=np.float32)
        for env in envs:
            env.reset()
            env.step(action)
        assert envs[0]._dashboard is not None
        assert envs[1]._dashboard is not None
        python = envs[0]._dashboard.store.snapshot()[1][0].decisions[0]
        numba = envs[1]._dashboard.store.snapshot()[1][0].decisions[0]
        assert numba == python
    finally:
        for env in envs:
            env.close()
