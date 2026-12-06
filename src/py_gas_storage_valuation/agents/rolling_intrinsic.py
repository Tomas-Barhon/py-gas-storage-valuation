"""Rolling intrinsic storage policy with monthly decisions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, isfinite, pi

import numpy as np

from py_gas_storage_valuation.data.storage import GasStorage
from py_gas_storage_valuation.envs.feasible_schedule import (
    DEFAULT_MONTH_DAYS,
    DecoderBackend,
    FeasibleSchedule,
    RightsConfiguration,
    _validate_backend,
)


@lru_cache(maxsize=32)
def _monthly_grid_transitions(
    capacity: float,
    rights: RightsConfiguration,
    days: int,
    grid_points: int,
    backend: DecoderBackend = "python",
) -> np.ndarray:
    """Feasible month-end grid states for each grid starting inventory.

    Reachability uses the decoder's actual daily bin rules, including a
    constant direction through the month and disconnected attainable sets.
    This matrix is shared between decisions and episodes with equal rights.
    """
    inventories = np.linspace(0.0, capacity, grid_points)
    injection_bins, withdrawal_bins = FeasibleSchedule._directional_bins(
        capacity, rights
    )
    if backend == "numba":
        from py_gas_storage_valuation.envs._numba_schedule import (
            grid_transitions,
        )

        reachable = grid_transitions(
            inventories,
            capacity,
            np.asarray(injection_bins, dtype=np.float64),
            np.asarray(withdrawal_bins, dtype=np.float64),
            days,
        )
        reachable.flags.writeable = False
        return reachable
    reachable = np.zeros((grid_points, grid_points), dtype=bool)
    for index, inventory in enumerate(inventories):
        intervals = FeasibleSchedule._monthly_reachable_intervals(
            float(inventory),
            capacity=capacity,
            injection_bins=injection_bins,
            withdrawal_bins=withdrawal_bins,
            days=days,
        )
        for lower, upper in intervals:
            reachable[index] |= (inventories >= lower) & (inventories <= upper)
    reachable.flags.writeable = False
    return reachable


@dataclass(slots=True)
class RollingIntrinsicAgent:
    """Re-optimize the observed forward curve at each monthly decision.

    Grid transitions use the environment's daily-rights reachability logic.
    The current decision is checked against the decoder; future plans may be
    projected at bin boundaries and are re-optimized next month. Increase
    ``grid_points`` to check the inventory-grid approximation.
    """

    storage: GasStorage
    days_per_month: tuple[int, ...] = DEFAULT_MONTH_DAYS
    grid_points: int = 501
    injection_costs: float = 0.0
    withdrawal_costs: float = 0.0
    decoder_backend: DecoderBackend = "numba"

    def __post_init__(self) -> None:
        FeasibleSchedule._validate_calendar_and_capacity(
            self.storage.capacity, self.days_per_month
        )
        _validate_backend(self.decoder_backend)
        if self.grid_points < 2:
            raise ValueError("The inventory grid needs at least two points.")
        if not all(
            isfinite(cost) and cost >= 0
            for cost in (self.injection_costs, self.withdrawal_costs)
        ):
            raise ValueError("Injection and withdrawal costs must be finite.")

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, None]:
        """Return an action/state pair like SAC for one observation."""
        del deterministic
        horizon = len(self.days_per_month)
        if observation.shape != (4 + 2 * horizon,):
            raise ValueError("Unexpected gas-storage observation shape.")
        phase = atan2(float(observation[0]), float(observation[1])) % (2 * pi)
        current_step = round(phase * horizon / (2 * pi)) % horizon
        return self.act(observation, current_step=current_step), None

    def act(self, observation: np.ndarray, *, current_step: int) -> np.ndarray:
        """Return monthly action multipliers, with past months zeroed."""
        horizon = len(self.days_per_month)
        if observation.shape != (4 + 2 * horizon,):
            raise ValueError("Unexpected gas-storage observation shape.")
        if not 0 <= current_step < horizon:
            raise ValueError("Decision month is outside the storage horizon.")
        inventory = float(observation[2])
        quotes = np.asarray(
            observation[4 + current_step : 4 + horizon], dtype=float
        )
        if not isfinite(inventory) or not np.all(np.isfinite(quotes)):
            raise ValueError("Inventory and observed quotes must be finite.")
        capacity = self.storage.capacity
        if not 0 <= inventory <= capacity:
            raise ValueError("Inventory is outside storage capacity.")

        rights = FeasibleSchedule._configuration(self.storage)
        grid = np.linspace(0.0, capacity, self.grid_points)
        future_value = np.full(self.grid_points, -np.inf)
        future_value[0] = 0.0  # empty at the terminal month boundary
        next_states: list[np.ndarray] = [
            np.empty(0, dtype=np.intp) for _ in range(horizon)
        ]
        for month in range(horizon - 1, current_step, -1):
            transitions = _monthly_grid_transitions(
                capacity,
                rights,
                self.days_per_month[month],
                self.grid_points,
                self.decoder_backend,
            )
            flows = grid[None, :] - grid[:, None]
            candidate = (
                future_value[None, :]
                - float(observation[4 + month]) * flows
                - self.injection_costs * np.maximum(flows, 0.0)
                - self.withdrawal_costs * np.maximum(-flows, 0.0)
            )
            candidate[~transitions] = -np.inf
            best = np.argmax(candidate, axis=1)
            future_value = candidate[np.arange(self.grid_points), best]
            next_states[month] = best

        injection_bins, withdrawal_bins = FeasibleSchedule._directional_bins(
            capacity, rights
        )
        attainable = FeasibleSchedule._monthly_reachable_intervals(
            inventory,
            capacity=capacity,
            injection_bins=injection_bins,
            withdrawal_bins=withdrawal_bins,
            days=self.days_per_month[current_step],
            backend=self.decoder_backend,
        )
        eligible = np.zeros(self.grid_points, dtype=bool)
        for lower, upper in attainable:
            eligible |= (grid >= lower) & (grid <= upper)
        flow = grid - inventory
        candidates = (
            future_value
            - quotes[0] * flow
            - self.injection_costs * np.maximum(flow, 0.0)
            - self.withdrawal_costs * np.maximum(-flow, 0.0)
        )
        candidates[~eligible] = -np.inf
        first = int(np.argmax(candidates))
        if not np.isfinite(candidates[first]):
            raise RuntimeError(
                "No terminal-feasible inventory grid transition; "
                "increase grid_points."
            )

        targets = [float(grid[first])]
        index = first
        for month in range(current_step + 1, horizon):
            index = int(next_states[month][index])
            targets.append(float(grid[index]))

        storage = GasStorage(
            capacity,
            self.storage._operating_rights,
            self.storage._storage_period,
            inventory,
        )
        action = np.zeros(horizon, dtype=np.float32)
        previous = inventory
        for month, target in enumerate(targets, start=current_step):
            month_end = FeasibleSchedule._monthly_reachable_intervals(
                previous,
                capacity=capacity,
                injection_bins=injection_bins,
                withdrawal_bins=withdrawal_bins,
                days=self.days_per_month[month],
                backend=self.decoder_backend,
            )
            minimum = month_end[0][0]
            maximum = month_end[-1][1]
            delta = target - previous
            available = (
                maximum - previous if delta >= 0 else previous - minimum
            )
            action[month] = np.float32(
                np.clip(delta / available if available else 0.0, -1.0, 1.0)
            )
            previous = target

        decoded = FeasibleSchedule.from_action(
            action,
            storage=storage,
            current_step=current_step,
            reachable_inventories=(
                FeasibleSchedule.precompute_reachable_inventories(
                    storage,
                    self.days_per_month,
                    backend=self.decoder_backend,
                )
            ),
            days_per_month=self.days_per_month,
            backend=self.decoder_backend,
        )
        # Only the current flow is executed. Float32 action rounding can put
        # a later planned inventory just below a rights-bin threshold, so the
        # decoder may project future hedge flows; they are re-solved monthly.
        expected_current_flow = targets[0] - inventory
        if not np.isclose(
            decoded.flows[current_step],
            expected_current_flow,
            rtol=0.0,
            atol=max(0.001, 1e-6 * capacity),
        ):
            raise RuntimeError(
                "Grid's current-month transition differs from the feasible "
                f"decoder: planned {expected_current_flow:.4f} MWh, "
                f"decoded {decoded.flows[current_step]:.4f} MWh."
            )
        return action
