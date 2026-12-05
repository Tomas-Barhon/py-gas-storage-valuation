"""Rolling intrinsic must choose monthly, rights-feasible physical plans."""

from typing import cast

import numpy as np
import pytest

from compare_agents import compare_paths
from py_gas_storage_valuation.agents.rolling_intrinsic import (
    RollingIntrinsicAgent,
)
from py_gas_storage_valuation.data.storage import (
    GasStorage,
    StorageOperatingRights,
)
from py_gas_storage_valuation.envs.feasible_schedule import FeasibleSchedule
from py_gas_storage_valuation.envs.gas_storage_env import GasStorageEnv
from py_gas_storage_valuation.prices.price_buffer import ForwardCurvePathBuffer


def _storage(
    *,
    inventory: float = 0.0,
    injection: float = 100.0,
    withdrawal: float = 100.0,
    injection_thresholds: tuple[float, ...] = (1.0,),
    injection_rates: tuple[float, ...] = (1.0,),
) -> GasStorage:
    return GasStorage(
        100.0,
        StorageOperatingRights(
            injection,
            withdrawal,
            np.asarray(injection_thresholds),
            np.array([1.0]),
            np.asarray(injection_rates),
            np.array([1.0]),
        ),
        _current_inventory=inventory,
    )


def _observation(inventory: float, quotes: tuple[float, float]) -> np.ndarray:
    return np.array([0, 1, inventory, 0, *quotes, 0, 0], dtype=np.float32)


def _decode(
    agent: RollingIntrinsicAgent, action: np.ndarray, inventory=0.0
) -> np.ndarray:
    storage = GasStorage(
        agent.storage.capacity,
        agent.storage._operating_rights,
        _current_inventory=inventory,
    )
    return FeasibleSchedule.from_action(
        action,
        storage=storage,
        current_step=0,
        reachable_inventories=FeasibleSchedule.precompute_reachable_inventories(
            storage, agent.days_per_month
        ),
        days_per_month=agent.days_per_month,
    ).flows


def test_positive_spread_buys_and_sells_once_per_month():
    agent = RollingIntrinsicAgent(
        _storage(), days_per_month=(1, 1), grid_points=101
    )
    profitable, state = agent.predict(_observation(0, (10, 20)))
    unprofitable, _ = agent.predict(_observation(0, (20, 10)))

    assert state is None
    np.testing.assert_array_equal(profitable, [1, -1])
    np.testing.assert_array_equal(unprofitable, [0, 0])
    np.testing.assert_allclose(_decode(agent, profitable), [100, -100])


def test_costs_eliminate_an_unprofitable_spread():
    agent = RollingIntrinsicAgent(
        _storage(),
        days_per_month=(1, 1),
        grid_points=101,
        injection_costs=2,
        withdrawal_costs=2,
    )
    action, _ = agent.predict(_observation(0, (10, 13)))
    np.testing.assert_array_equal(action, [0, 0])


def test_daily_step_rights_allow_non_greedy_crossing():
    agent = RollingIntrinsicAgent(
        _storage(
            injection=20,
            withdrawal=100,
            injection_thresholds=(0.5, 1.0),
            injection_rates=(1.0, 0.1),
        ),
        days_per_month=(2, 4),
        grid_points=101,
    )
    action = agent.act(_observation(40, (5, 20)), current_step=0)
    flows = _decode(agent, action, inventory=40)

    # Near 40 -> 50 -> 70 is feasible; greedy 40 -> 60 -> 62 is inferior.
    assert flows[0] >= 29 - 1e-4
    assert sum(flows) == pytest.approx(-40, abs=1e-4)


def test_grid_resolution_converges_towards_continuous_optimum():
    coarse = RollingIntrinsicAgent(
        _storage(injection=33.3, withdrawal=33.3),
        days_per_month=(1, 1),
        grid_points=11,
    )
    fine = RollingIntrinsicAgent(
        _storage(injection=33.3, withdrawal=33.3),
        days_per_month=(1, 1),
        grid_points=101,
    )

    coarse_flow = _decode(
        coarse, coarse.predict(_observation(0, (10, 20)))[0]
    )[0]
    fine_flow = _decode(fine, fine.predict(_observation(0, (10, 20)))[0])[0]
    assert coarse_flow == pytest.approx(30)
    assert fine_flow == pytest.approx(33)


def _price_path() -> np.ndarray:
    path = np.zeros((12, 12, 2), dtype=np.float32)
    for month in range(12):
        path[month, month:, :] = 10.0
    path[0, 1, :] = 20.0
    return path


class _Paths:
    def __init__(self, path: np.ndarray):
        self.path = path

    def get_path(self) -> np.ndarray:
        return self.path.copy()


def test_future_settlements_do_not_change_first_month_decision():
    first, second = _price_path(), _price_path()
    second[1, 1:, :] = 100.0
    agent = RollingIntrinsicAgent(_storage(), grid_points=101)
    env_a = GasStorageEnv(
        _storage(), cast(ForwardCurvePathBuffer, _Paths(first))
    )
    env_b = GasStorageEnv(
        _storage(), cast(ForwardCurvePathBuffer, _Paths(second))
    )

    observed_a, _ = env_a.reset()
    observed_b, _ = env_b.reset()
    np.testing.assert_array_equal(observed_a, observed_b)
    np.testing.assert_array_equal(
        agent.predict(observed_a)[0], agent.predict(observed_b)[0]
    )


def test_paired_comparison_uses_identical_environment_accounting():
    agent = RollingIntrinsicAgent(_storage(), grid_points=101)
    path = _price_path()
    original = path.copy()
    kwargs = {
        "_capacity": 100.0,
        "_operating_rights": agent.storage._operating_rights,
    }

    results = compare_paths(
        cast(ForwardCurvePathBuffer, _Paths(path)),
        agent,
        agent,
        kwargs,
        episodes=2,
    )

    assert results.shape == (2, 2)
    np.testing.assert_array_equal(results[:, 0], results[:, 1])
    np.testing.assert_allclose(results, 1000.0)
    np.testing.assert_array_equal(path, original)
