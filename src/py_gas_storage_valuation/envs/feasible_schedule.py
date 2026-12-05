"""Decode storage actions into terminal-feasible physical schedules."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, nextafter
from typing import Literal, Self

import numpy as np

from py_gas_storage_valuation.data.storage import GasStorage

type InventoryIntervals = tuple[tuple[float, float], ...]
type ReachableInventories = tuple[InventoryIntervals, ...]
type DailyBins = tuple[tuple[float, float, float], ...]
type DecoderBackend = Literal["python", "numba"]
type RightsConfiguration = tuple[
    float,
    float,
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
]

# April through March in a non-leap storage year; override for leap years.
DEFAULT_MONTH_DAYS = (30, 31, 30, 31, 31, 30, 31, 30, 31, 31, 28, 31)


def _validate_backend(backend: str) -> None:
    if backend not in ("python", "numba"):
        raise ValueError(f"Unknown schedule decoder backend: {backend!r}.")


@lru_cache(maxsize=32)
def _packed_intervals(
    reachable: ReachableInventories,
) -> tuple[np.ndarray, np.ndarray]:
    """Share immutable Numba input arrays across repeated monthly decisions."""
    widest = max(1, *(len(intervals) for intervals in reachable))
    packed = np.zeros((len(reachable), widest, 2), dtype=np.float64)
    counts = np.asarray(
        [len(intervals) for intervals in reachable], dtype=np.int64
    )
    for month, intervals in enumerate(reachable):
        if intervals:
            packed[month, : len(intervals)] = intervals
    packed.flags.writeable = False
    counts.flags.writeable = False
    return packed, counts


@lru_cache(maxsize=32)
def _numeric_bins(bins: DailyBins) -> np.ndarray:
    values = np.asarray(bins, dtype=np.float64)
    values.flags.writeable = False
    return values


def _as_intervals(array: np.ndarray) -> InventoryIntervals:
    return tuple((float(lower), float(upper)) for lower, upper in array)


def _merge_intervals(
    intervals: list[tuple[float, float]],
) -> InventoryIntervals:
    """Union closed intervals, including adjacent floating-point endpoints."""
    merged: list[tuple[float, float]] = []
    for lower, upper in sorted(intervals):
        if merged and lower <= nextafter(merged[-1][1], float("inf")):
            merged[-1] = (merged[-1][0], max(merged[-1][1], upper))
        else:
            merged.append((lower, upper))
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class ScheduleDecision:
    """The current month's inventory request and its feasible projection."""

    inventory_before: float
    requested_inventory: float
    selected_inventory: float
    injection_attainable: InventoryIntervals
    withdrawal_attainable: InventoryIntervals
    attainable: InventoryIntervals
    terminal_reachable: InventoryIntervals
    feasible: InventoryIntervals


@dataclass(frozen=True, slots=True)
class FeasibleSchedule:
    """Physical flows in MWh, indexed by absolute delivery month.

    ``flows`` includes zeroes for expired months. Creating a schedule must
    not change the storage's actual inventory; the environment executes only
    the current month's flow after using the schedule for futures positions.
    """

    flows: np.ndarray
    decision: ScheduleDecision | None = None

    @staticmethod
    def _configuration(storage: GasStorage) -> RightsConfiguration:
        """Snapshot rights values for cache keys and directional bins."""
        rights = storage._operating_rights
        return (
            float(rights.max_injection_mwh_per_day),
            float(rights.max_withdrawal_mwh_per_day),
            tuple(map(float, rights.injection_bin_upper_thresholds)),
            tuple(map(float, rights.withdrawal_bin_upper_thresholds)),
            tuple(map(float, rights.injection_rates)),
            tuple(map(float, rights.withdrawal_rates)),
        )

    @staticmethod
    def _validate_calendar_and_capacity(
        capacity: float, days_per_month: tuple[int, ...]
    ) -> None:
        """Check shared schedule inputs."""
        if not days_per_month or any(
            not isinstance(days, int) or days <= 0 for days in days_per_month
        ):
            raise ValueError("Each month must have a positive number of days.")
        if not isfinite(capacity) or capacity <= 0:
            raise ValueError("Storage capacity must be positive and finite.")

    @classmethod
    def precompute_reachable_inventories(
        cls,
        storage: GasStorage,
        days_per_month: tuple[int, ...] = DEFAULT_MONTH_DAYS,
        *,
        backend: DecoderBackend = "python",
    ) -> ReachableInventories:
        """Return year-end-emptyable inventories at each month boundary.

        ``result[m]`` is the inventory set just before month ``m``;
        ``result[horizon]`` is exactly zero. Equal rights and calendars share
        a cached result across environments in the same process.
        """
        cls._validate_calendar_and_capacity(storage.capacity, days_per_month)
        _validate_backend(backend)
        if backend == "numba":
            return cls._cached_reachable_inventories_numba(
                float(storage.capacity),
                cls._configuration(storage),
                tuple(days_per_month),
            )
        return cls._cached_reachable_inventories(
            float(storage.capacity),
            cls._configuration(storage),
            tuple(days_per_month),
        )

    @staticmethod
    @lru_cache(maxsize=32)
    def _cached_reachable_inventories(
        capacity: float,
        configuration: RightsConfiguration,
        days_per_month: tuple[int, ...],
    ) -> ReachableInventories:
        """Compute backward sets once per immutable storage configuration."""
        injection_bins, withdrawal_bins = FeasibleSchedule._directional_bins(
            capacity, configuration
        )
        horizon = len(days_per_month)
        reachable: list[InventoryIntervals] = [()] * (horizon + 1)
        reachable[horizon] = ((0.0, 0.0),)
        for month in range(horizon - 1, -1, -1):
            reachable[month] = FeasibleSchedule._month_predecessors(
                reachable[month + 1],
                injection_bins=injection_bins,
                withdrawal_bins=withdrawal_bins,
                days=days_per_month[month],
            )
        return tuple(reachable)

    @staticmethod
    @lru_cache(maxsize=32)
    def _cached_reachable_inventories_numba(
        capacity: float,
        configuration: RightsConfiguration,
        days_per_month: tuple[int, ...],
    ) -> ReachableInventories:
        from py_gas_storage_valuation.envs._numba_schedule import backward_sets

        injection_bins, withdrawal_bins = FeasibleSchedule._directional_bins(
            capacity, configuration
        )
        packed, counts = backward_sets(
            _numeric_bins(injection_bins),
            _numeric_bins(withdrawal_bins),
            np.asarray(days_per_month, dtype=np.int64),
        )
        return tuple(
            _as_intervals(packed[month, : counts[month]])
            for month in range(len(counts))
        )

    @staticmethod
    def _bins(
        capacity: float,
        thresholds: tuple[float, ...],
        rates: tuple[float, ...],
        nominal: float,
    ) -> DailyBins:
        """Return daily MWh limits using the rights' exact bin convention."""
        bins: list[tuple[float, float, float]] = []
        lower = 0.0
        for index, (threshold, rate) in enumerate(
            zip(thresholds, rates, strict=True)
        ):
            boundary = threshold * capacity
            if index < len(thresholds) - 1:
                # Match daily_limits' rounded inventory / capacity comparison.
                while boundary / capacity < threshold:
                    boundary = nextafter(boundary, float("inf"))
                previous = nextafter(boundary, float("-inf"))
                while previous >= 0 and previous / capacity >= threshold:
                    boundary = previous
                    previous = nextafter(boundary, float("-inf"))
            upper = (
                capacity
                if index == len(thresholds) - 1
                else nextafter(boundary, float("-inf"))
            )
            if lower <= upper:
                bins.append((lower, upper, rate * nominal))
            lower = boundary
        return tuple(bins)

    @classmethod
    def _directional_bins(
        cls, capacity: float, configuration: RightsConfiguration
    ) -> tuple[DailyBins, DailyBins]:
        injection, withdrawal, injection_edges, withdrawal_edges, ir, wr = (
            configuration
        )
        return (
            cls._bins(capacity, injection_edges, ir, injection),
            cls._bins(capacity, withdrawal_edges, wr, withdrawal),
        )

    @staticmethod
    def _daily_predecessors(
        target: InventoryIntervals,
        *,
        bins: DailyBins,
        injection: bool,
    ) -> InventoryIntervals:
        """Find starting inventories that can reach the target in one day."""
        predecessors: list[tuple[float, float]] = []
        for bin_lower, bin_upper, limit in bins:
            for target_lower, target_upper in target:
                if injection:
                    lower = max(bin_lower, target_lower - limit)
                    upper = min(bin_upper, target_upper)
                else:
                    lower = max(bin_lower, target_lower)
                    upper = min(bin_upper, target_upper + limit)
                if lower <= upper:
                    predecessors.append((lower, upper))
        return _merge_intervals(predecessors)

    @staticmethod
    def _daily_successors(
        start: InventoryIntervals,
        *,
        bins: DailyBins,
        capacity: float,
        injection: bool,
    ) -> InventoryIntervals:
        """Find inventories attainable after one day in one direction."""
        successors: list[tuple[float, float]] = []
        for bin_lower, bin_upper, limit in bins:
            for start_lower, start_upper in start:
                lower = max(bin_lower, start_lower)
                upper = min(bin_upper, start_upper)
                if lower <= upper:
                    if injection:
                        successors.append(
                            (lower, min(capacity, upper + limit))
                        )
                    else:
                        successors.append((max(0.0, lower - limit), upper))
        return _merge_intervals(successors)

    @classmethod
    def _month_predecessors(
        cls,
        target: InventoryIntervals,
        *,
        injection_bins: DailyBins,
        withdrawal_bins: DailyBins,
        days: int,
    ) -> InventoryIntervals:
        """Find month starts reaching target without reversing flow."""
        predecessors = []
        for bins, injection in (
            (injection_bins, True),
            (withdrawal_bins, False),
        ):
            current = target
            for _ in range(days):
                current = cls._daily_predecessors(
                    current, bins=bins, injection=injection
                )
            predecessors.extend(current)
        return _merge_intervals(predecessors)

    @classmethod
    def _monthly_reachable_intervals(
        cls,
        inventory: float,
        *,
        capacity: float,
        injection_bins: DailyBins,
        withdrawal_bins: DailyBins,
        days: int,
        directions: dict[str, InventoryIntervals] | None = None,
        backend: DecoderBackend = "python",
    ) -> InventoryIntervals:
        """Return month-end inventory sets with no daily flow reversal."""
        _validate_backend(backend)
        if days <= 0:
            raise ValueError("Month must have a positive number of days.")
        if not isfinite(inventory) or not 0 <= inventory <= capacity:
            raise ValueError("Inventory must be between zero and capacity.")
        if backend == "numba":
            from py_gas_storage_valuation.envs._numba_schedule import (
                month_successors,
            )

            attainable, injection, withdrawal = month_successors(
                inventory,
                capacity,
                _numeric_bins(injection_bins),
                _numeric_bins(withdrawal_bins),
                days,
            )
            if directions is not None:
                directions["injection"] = _as_intervals(injection)
                directions["withdrawal"] = _as_intervals(withdrawal)
            return _as_intervals(attainable)
        endpoints: list[tuple[float, float]] = []
        for bins, injection in (
            (withdrawal_bins, False),
            (injection_bins, True),
        ):
            current = ((inventory, inventory),)
            for _ in range(days):
                following = cls._daily_successors(
                    current,
                    bins=bins,
                    capacity=capacity,
                    injection=injection,
                )
                if following == current:
                    break  # A fixed-point interval stays fixed for the month.
                current = following
            if directions is not None:
                directions["injection" if injection else "withdrawal"] = (
                    current
                )
            endpoints.extend(current)
        return _merge_intervals(endpoints)

    @staticmethod
    def _project_inventory(
        requested: float,
        attainable: InventoryIntervals,
        reachable: InventoryIntervals,
    ) -> float:
        """Project onto attainable inventories that can still finish empty."""
        if not isfinite(requested):
            raise ValueError("Inventory request must be finite.")
        candidates = []
        for attainable_lower, attainable_upper in attainable:
            for reachable_lower, reachable_upper in reachable:
                low = max(attainable_lower, reachable_lower)
                high = min(attainable_upper, reachable_upper)
                if low <= high:
                    candidates.append(min(max(requested, low), high))
        if not candidates:
            raise ValueError("No terminal-feasible monthly inventory exists.")
        return min(
            candidates, key=lambda value: (abs(value - requested), value)
        )

    @classmethod
    def from_action(
        cls,
        action: np.ndarray,
        *,
        storage: GasStorage,
        current_step: int,
        reachable_inventories: ReachableInventories,
        days_per_month: tuple[int, ...] = DEFAULT_MONTH_DAYS,
        diagnostics: bool = False,
        backend: DecoderBackend = "python",
    ) -> Self:
        """Decode remaining-month multipliers without mutating ``storage``.

        ``reachable_inventories[month + 1]`` contains inventories from which
        zero is reachable after month ``month``. Reuse the same storage and
        calendar that were passed to ``precompute_reachable_inventories``.
        """
        cls._validate_calendar_and_capacity(storage.capacity, days_per_month)
        _validate_backend(backend)
        horizon = len(days_per_month)
        if len(reachable_inventories) != horizon + 1:
            raise ValueError(
                "Reachability must have one entry per month boundary."
            )
        if action.shape != (horizon,):
            raise ValueError(f"Action must have shape ({horizon},).")
        if not 0 <= current_step < horizon:
            raise ValueError("current_step must be within the horizon.")
        if not np.all(np.isfinite(action)) or np.any(np.abs(action) > 1):
            raise ValueError(
                "Action multipliers must be finite and in [-1, 1]."
            )

        flows = np.zeros(horizon, dtype=np.float64)
        decision = None
        inventory = float(storage._current_inventory)
        if not isfinite(inventory) or not 0 <= inventory <= storage.capacity:
            raise ValueError("Inventory must be between zero and capacity.")

        injection_bins, withdrawal_bins = cls._directional_bins(
            storage.capacity, cls._configuration(storage)
        )
        if backend == "numba":
            from py_gas_storage_valuation.envs._numba_schedule import decode

            reachable, counts = _packed_intervals(reachable_inventories)
            (
                flows,
                before,
                requested,
                selected,
                attainable,
                injection,
                withdrawal,
            ) = decode(
                action,
                inventory,
                storage.capacity,
                _numeric_bins(injection_bins),
                _numeric_bins(withdrawal_bins),
                np.asarray(days_per_month, dtype=np.int64),
                reachable,
                counts,
                current_step,
            )
            if diagnostics:
                attainable_intervals = _as_intervals(attainable)
                terminal = reachable_inventories[current_step + 1]
                feasible = _merge_intervals(
                    [
                        (max(a, c), min(b, d))
                        for a, b in attainable_intervals
                        for c, d in terminal
                        if max(a, c) <= min(b, d)
                    ]
                )
                decision = ScheduleDecision(
                    inventory_before=before,
                    requested_inventory=requested,
                    selected_inventory=selected,
                    injection_attainable=_as_intervals(injection),
                    withdrawal_attainable=_as_intervals(withdrawal),
                    attainable=attainable_intervals,
                    terminal_reachable=terminal,
                    feasible=feasible,
                )
            return cls(flows=flows, decision=decision)
        for month in range(current_step, horizon):
            directions: dict[str, InventoryIntervals] | None = (
                {} if diagnostics and month == current_step else None
            )
            attainable = cls._monthly_reachable_intervals(
                inventory,
                capacity=storage.capacity,
                injection_bins=injection_bins,
                withdrawal_bins=withdrawal_bins,
                days=days_per_month[month],
                directions=directions,
            )
            minimum, maximum = attainable[0][0], attainable[-1][1]
            multiplier = float(action[month])
            proposed_flow = multiplier * (
                maximum - inventory if multiplier >= 0 else inventory - minimum
            )
            next_inventory = cls._project_inventory(
                requested=inventory + proposed_flow,
                attainable=attainable,
                reachable=reachable_inventories[month + 1],
            )
            if diagnostics and month == current_step:
                assert directions is not None
                feasible = _merge_intervals(
                    [
                        (max(a, c), min(b, d))
                        for a, b in attainable
                        for c, d in reachable_inventories[month + 1]
                        if max(a, c) <= min(b, d)
                    ]
                )
                decision = ScheduleDecision(
                    inventory_before=inventory,
                    requested_inventory=inventory + proposed_flow,
                    selected_inventory=next_inventory,
                    injection_attainable=directions["injection"],
                    withdrawal_attainable=directions["withdrawal"],
                    attainable=attainable,
                    terminal_reachable=reachable_inventories[month + 1],
                    feasible=feasible,
                )
            flows[month] = next_inventory - inventory
            inventory = next_inventory

        return cls(flows=flows, decision=decision)
