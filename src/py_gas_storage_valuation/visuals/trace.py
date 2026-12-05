"""Immutable, operator-visible records from a gas-storage rollout.

No renderer or price simulator is imported here. Dates and scenario IDs are
optional because the current price paths provide neither.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from threading import Lock

import numpy as np

from py_gas_storage_valuation.data.storage import StorageOperatingRights
from py_gas_storage_valuation.envs.feasible_schedule import (
    InventoryIntervals,
    ScheduleDecision,
)


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    event: str
    contract: str | None
    quantity_mwh: float | None
    price_eur_mwh: float | None
    cash_change_eur: float | None
    pnl_eur: float


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    index: int
    observation_before: tuple[float, ...]
    observation_after: tuple[float, ...]
    action: tuple[float, ...]
    requested_inventory_mwh: float
    executed_inventory_mwh: float
    injection_attainable: InventoryIntervals
    withdrawal_attainable: InventoryIntervals
    attainable: InventoryIntervals
    terminal_reachable: InventoryIntervals
    feasible: InventoryIntervals
    physical_flow_mwh: float
    schedule_mwh: tuple[float, ...]
    observed_curve_eur_mwh: tuple[float, ...]
    settlement_curve_eur_mwh: tuple[float, ...]
    positions_before_mwh: tuple[float, ...]
    positions_after_mwh: tuple[float, ...]
    physical_cash_eur: float
    costs_eur: float
    futures_pnl_eur: float
    reward_eur: float
    ledger: tuple[LedgerEntry, ...]
    terminated: bool
    truncated: bool

    @property
    def inventory_before_mwh(self) -> float:
        return self.observation_before[2]

    @property
    def inventory_after_mwh(self) -> float:
        return self.observation_after[2]

    @property
    def pnl_before_eur(self) -> float:
        return self.observation_before[3]

    @property
    def pnl_after_eur(self) -> float:
        return self.observation_after[3]


@dataclass(frozen=True, slots=True)
class EpisodeTrace:
    episode_id: int
    opening_observation: tuple[float, ...]
    capacity_mwh: float
    delivery_ids: tuple[str, ...]
    max_injection_mwh_per_day: float
    max_withdrawal_mwh_per_day: float
    injection_bins: tuple[tuple[float, float], ...]
    withdrawal_bins: tuple[tuple[float, float], ...]
    scenario_id: str | None = None
    policy_label: str | None = None
    decisions: tuple[DecisionRecord, ...] = ()
    status: str = "running"

    @property
    def opening_inventory_mwh(self) -> float:
        return self.opening_observation[2]

    @property
    def opening_pnl_eur(self) -> float:
        return self.opening_observation[3]


def _values(array: np.ndarray) -> tuple[float, ...]:
    # Tuple conversion takes a copy even if the buffer reuses its arrays.
    return tuple(float(value) for value in array)


class EpisodeStore:
    """One writer, concurrent browser readers; snapshots never mutate."""

    def __init__(self, retention: int = 2):
        if retention <= 0:
            raise ValueError("Episode retention must be positive.")
        self._episodes: deque[EpisodeTrace] = deque(maxlen=retention)
        self._lock = Lock()
        self._revision = 0
        self._next_id = 1

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def snapshot(self) -> tuple[int, tuple[EpisodeTrace, ...]]:
        with self._lock:
            return self._revision, tuple(self._episodes)

    def start_episode(
        self,
        *,
        opening_observation: np.ndarray,
        capacity: float,
        rights: StorageOperatingRights,
        n_months: int,
        delivery_ids: tuple[str, ...] | None = None,
        scenario_id: str | None = None,
        policy_label: str | None = None,
    ) -> EpisodeTrace:
        if delivery_ids is None:
            delivery_ids = tuple(f"Month {m + 1}" for m in range(n_months))
        if len(delivery_ids) != n_months:
            raise ValueError("One delivery ID is required per contract.")
        opening = _values(opening_observation)
        if len(opening) != 4 + 2 * n_months:
            raise ValueError("Unexpected policy observation shape.")
        episode = EpisodeTrace(
            episode_id=self._next_id,
            opening_observation=opening,
            capacity_mwh=float(capacity),
            delivery_ids=delivery_ids,
            max_injection_mwh_per_day=float(rights.max_injection_mwh_per_day),
            max_withdrawal_mwh_per_day=float(
                rights.max_withdrawal_mwh_per_day
            ),
            injection_bins=tuple(
                (float(edge), float(rate))
                for edge, rate in zip(
                    rights.injection_bin_upper_thresholds,
                    rights.injection_rates,
                    strict=True,
                )
            ),
            withdrawal_bins=tuple(
                (float(edge), float(rate))
                for edge, rate in zip(
                    rights.withdrawal_bin_upper_thresholds,
                    rights.withdrawal_rates,
                    strict=True,
                )
            ),
            scenario_id=scenario_id,
            policy_label=policy_label,
        )
        with self._lock:
            if self._episodes and self._episodes[-1].status == "running":
                self._episodes[-1] = replace(
                    self._episodes[-1], status="interrupted"
                )
            self._episodes.append(episode)
            self._next_id += 1
            self._revision += 1
        return episode

    def record_step(
        self,
        *,
        observation_before: np.ndarray,
        observation_after: np.ndarray,
        action: np.ndarray,
        decision: ScheduleDecision,
        settlement_curve: np.ndarray,
        schedule: np.ndarray,
        physical_cash: float,
        costs: float,
        futures_pnl: float,
        reward: float,
        terminated: bool,
        truncated: bool,
    ) -> DecisionRecord:
        before = _values(observation_before)
        after = _values(observation_after)
        action_values = _values(action)
        settled = _values(settlement_curve)
        schedule_values = _values(schedule)
        n_months = len(action_values)
        with self._lock:
            if not self._episodes or self._episodes[-1].status != "running":
                raise RuntimeError("Open an episode before recording a step.")
            episode = self._episodes[-1]
            index = len(episode.decisions)
            previous = episode.decisions[-1] if episode.decisions else None
            if index >= n_months:
                raise RuntimeError("Episode already has all decisions.")
            positions_before = before[4 + n_months :]
            positions_after = after[4 + n_months :]
            ledger = [
                LedgerEntry(
                    "physical delivery",
                    episode.delivery_ids[index],
                    schedule_values[index],
                    settled[index],
                    float(physical_cash),
                    float(physical_cash),
                )
            ]
            if costs:
                ledger.append(
                    LedgerEntry(
                        "operating cost",
                        episode.delivery_ids[index],
                        abs(schedule_values[index]),
                        float(costs) / abs(schedule_values[index]),
                        -float(costs),
                        -float(costs),
                    )
                )
            if previous is not None:
                for m in range(index, n_months):
                    qty = positions_before[m]
                    if qty:
                        price_change = (
                            settled[m] - previous.settlement_curve_eur_mwh[m]
                        )
                        ledger.append(
                            LedgerEntry(
                                "held-futures mark-to-market",
                                episode.delivery_ids[m],
                                qty,
                                price_change,
                                None,  # P&L, not an asserted cash transfer.
                                qty * price_change,
                            )
                        )
            record = DecisionRecord(
                index=index,
                observation_before=before,
                observation_after=after,
                action=action_values,
                requested_inventory_mwh=decision.requested_inventory,
                executed_inventory_mwh=decision.selected_inventory,
                injection_attainable=decision.injection_attainable,
                withdrawal_attainable=decision.withdrawal_attainable,
                attainable=decision.attainable,
                terminal_reachable=decision.terminal_reachable,
                feasible=decision.feasible,
                physical_flow_mwh=schedule_values[index],
                schedule_mwh=schedule_values,
                observed_curve_eur_mwh=before[4 : 4 + n_months],
                settlement_curve_eur_mwh=settled,
                positions_before_mwh=positions_before,
                positions_after_mwh=positions_after,
                physical_cash_eur=float(physical_cash),
                costs_eur=float(costs),
                futures_pnl_eur=float(futures_pnl),
                reward_eur=float(reward),
                ledger=tuple(ledger),
                terminated=bool(terminated),
                truncated=bool(truncated),
            )
            status = (
                "terminated"
                if terminated
                else "truncated"
                if truncated
                else "running"
            )
            self._episodes[-1] = replace(
                episode,
                decisions=(*episode.decisions, record),
                status=status,
            )
            self._revision += 1
        return record

    def clear(self) -> None:
        with self._lock:
            self._episodes.clear()
            self._revision += 1
