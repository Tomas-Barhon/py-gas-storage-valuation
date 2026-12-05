"""Array-only interval kernels for the optional compiled schedule backend.

Each interval is a closed pair of float64 MWh endpoints. Arrays are sorted and
merged after every daily transition; the direction is fixed for the month.
Keep the Python reference in feasible_schedule.py for differential checks.
"""

from math import inf, nextafter

import numpy as np
from numba import njit


@njit(cache=True)
def _merge(candidates: np.ndarray, count: int) -> np.ndarray:
    # Match sorted((lower, upper)) and the one-ULP adjacency rule in Python.
    for index in range(1, count):
        lower = candidates[index, 0]
        upper = candidates[index, 1]
        position = index
        while position > 0 and (
            candidates[position - 1, 0] > lower
            or (
                candidates[position - 1, 0] == lower
                and candidates[position - 1, 1] > upper
            )
        ):
            candidates[position, 0] = candidates[position - 1, 0]
            candidates[position, 1] = candidates[position - 1, 1]
            position -= 1
        candidates[position, 0] = lower
        candidates[position, 1] = upper

    merged = np.empty((count, 2), dtype=np.float64)
    used = 0
    for index in range(count):
        lower = candidates[index, 0]
        upper = candidates[index, 1]
        if used > 0 and lower <= nextafter(merged[used - 1, 1], inf):
            if upper > merged[used - 1, 1]:
                merged[used - 1, 1] = upper
        else:
            merged[used, 0] = lower
            merged[used, 1] = upper
            used += 1
    return merged[:used]


@njit(cache=True)
def _day_successors(
    start: np.ndarray, bins: np.ndarray, capacity: float, injection: bool
) -> np.ndarray:
    candidates = np.empty((len(bins) * len(start), 2), dtype=np.float64)
    used = 0
    for bin_index in range(len(bins)):
        bin_lower, bin_upper, limit = bins[bin_index]
        for start_index in range(len(start)):
            lower = max(bin_lower, start[start_index, 0])
            upper = min(bin_upper, start[start_index, 1])
            if lower <= upper:
                if injection:
                    candidates[used, 0] = lower
                    candidates[used, 1] = min(capacity, upper + limit)
                else:
                    candidates[used, 0] = max(0.0, lower - limit)
                    candidates[used, 1] = upper
                used += 1
    return _merge(candidates, used)


@njit(cache=True)
def _day_predecessors(
    target: np.ndarray, bins: np.ndarray, injection: bool
) -> np.ndarray:
    candidates = np.empty((len(bins) * len(target), 2), dtype=np.float64)
    used = 0
    for bin_index in range(len(bins)):
        bin_lower, bin_upper, limit = bins[bin_index]
        for target_index in range(len(target)):
            target_lower, target_upper = target[target_index]
            if injection:
                lower = max(bin_lower, target_lower - limit)
                upper = min(bin_upper, target_upper)
            else:
                lower = max(bin_lower, target_lower)
                upper = min(bin_upper, target_upper + limit)
            if lower <= upper:
                candidates[used, 0] = lower
                candidates[used, 1] = upper
                used += 1
    return _merge(candidates, used)


@njit(cache=True)
def _equal(left: np.ndarray, right: np.ndarray) -> bool:
    if len(left) != len(right):
        return False
    for index in range(len(left)):
        if (
            left[index, 0] != right[index, 0]
            or left[index, 1] != right[index, 1]
        ):
            return False
    return True


@njit(cache=True)
def month_successors(
    inventory: float,
    capacity: float,
    injection_bins: np.ndarray,
    withdrawal_bins: np.ndarray,
    days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return merged attainable, injection-only, and withdrawal-only sets."""
    if days <= 0:
        raise ValueError("Month must have a positive number of days.")
    if not np.isfinite(inventory) or not 0 <= inventory <= capacity:
        raise ValueError("Inventory must be between zero and capacity.")
    initial = np.empty((1, 2), dtype=np.float64)
    initial[0, 0] = initial[0, 1] = inventory
    withdrawal = initial
    for _ in range(days):
        following = _day_successors(
            withdrawal, withdrawal_bins, capacity, False
        )
        if _equal(following, withdrawal):
            break
        withdrawal = following
    injection = initial
    for _ in range(days):
        following = _day_successors(injection, injection_bins, capacity, True)
        if _equal(following, injection):
            break
        injection = following
    combined = np.empty(
        (len(withdrawal) + len(injection), 2), dtype=np.float64
    )
    combined[: len(withdrawal)] = withdrawal
    combined[len(withdrawal) :] = injection
    return _merge(combined, len(combined)), injection, withdrawal


@njit(cache=True)
def month_predecessors(
    target: np.ndarray,
    injection_bins: np.ndarray,
    withdrawal_bins: np.ndarray,
    days: int,
) -> np.ndarray:
    injection = target
    withdrawal = target
    for _ in range(days):
        injection = _day_predecessors(injection, injection_bins, True)
        withdrawal = _day_predecessors(withdrawal, withdrawal_bins, False)
    combined = np.empty(
        (len(injection) + len(withdrawal), 2), dtype=np.float64
    )
    combined[: len(injection)] = injection
    combined[len(injection) :] = withdrawal
    return _merge(combined, len(combined))


@njit(cache=True)
def backward_sets(
    injection_bins: np.ndarray,
    withdrawal_bins: np.ndarray,
    days_per_month: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    horizon = len(days_per_month)
    # The number of disjoint intervals is data-dependent. Compute each month
    # separately, then pack the final sets for one-call decoding.
    sets = []
    terminal = np.zeros((1, 2), dtype=np.float64)
    sets.append(terminal)
    for month in range(horizon - 1, -1, -1):
        sets.append(
            month_predecessors(
                sets[-1],
                injection_bins,
                withdrawal_bins,
                days_per_month[month],
            )
        )
    widest = 1
    for intervals in sets:
        widest = max(widest, len(intervals))
    packed = np.zeros((horizon + 1, widest, 2), dtype=np.float64)
    counts = np.zeros(horizon + 1, dtype=np.int64)
    for index in range(horizon + 1):
        intervals = sets[horizon - index]
        counts[index] = len(intervals)
        packed[index, : len(intervals)] = intervals
    return packed, counts


@njit(cache=True)
def _project(
    requested: float, attainable: np.ndarray, reachable: np.ndarray
) -> float:
    found = False
    selected = 0.0
    best_distance = inf
    for a in range(len(attainable)):
        for r in range(len(reachable)):
            lower = max(attainable[a, 0], reachable[r, 0])
            upper = min(attainable[a, 1], reachable[r, 1])
            if lower <= upper:
                candidate = min(max(requested, lower), upper)
                distance = abs(candidate - requested)
                if (
                    not found
                    or distance < best_distance
                    or (distance == best_distance and candidate < selected)
                ):
                    found = True
                    best_distance = distance
                    selected = candidate
    if not found:
        raise ValueError("No terminal-feasible monthly inventory exists.")
    return selected


@njit(cache=True)
def decode(
    action: np.ndarray,
    inventory: float,
    capacity: float,
    injection_bins: np.ndarray,
    withdrawal_bins: np.ndarray,
    days_per_month: np.ndarray,
    reachable: np.ndarray,
    counts: np.ndarray,
    current_step: int,
) -> tuple[
    np.ndarray, float, float, float, np.ndarray, np.ndarray, np.ndarray
]:
    horizon = len(days_per_month)
    flows = np.zeros(horizon, dtype=np.float64)
    before = inventory
    requested = inventory
    selected = inventory
    current_attainable = np.empty((0, 2), dtype=np.float64)
    current_injection = np.empty((0, 2), dtype=np.float64)
    current_withdrawal = np.empty((0, 2), dtype=np.float64)
    for month in range(current_step, horizon):
        attainable, injection, withdrawal = month_successors(
            inventory,
            capacity,
            injection_bins,
            withdrawal_bins,
            days_per_month[month],
        )
        minimum, maximum = attainable[0, 0], attainable[-1, 1]
        multiplier = float(action[month])
        proposed_flow = multiplier * (
            maximum - inventory if multiplier >= 0 else inventory - minimum
        )
        next_inventory = _project(
            inventory + proposed_flow,
            attainable,
            reachable[month + 1, : counts[month + 1]],
        )
        if month == current_step:
            before = inventory
            requested = inventory + proposed_flow
            selected = next_inventory
            current_attainable = attainable
            current_injection = injection
            current_withdrawal = withdrawal
        flows[month] = next_inventory - inventory
        inventory = next_inventory
    return (
        flows,
        before,
        requested,
        selected,
        current_attainable,
        current_injection,
        current_withdrawal,
    )


@njit(cache=True)
def grid_transitions(
    inventories: np.ndarray,
    capacity: float,
    injection_bins: np.ndarray,
    withdrawal_bins: np.ndarray,
    days: int,
) -> np.ndarray:
    reachable = np.zeros((len(inventories), len(inventories)), dtype=np.bool_)
    for start in range(len(inventories)):
        intervals, _, _ = month_successors(
            inventories[start], capacity, injection_bins, withdrawal_bins, days
        )
        for end in range(len(inventories)):
            candidate = inventories[end]
            for index in range(len(intervals)):
                if intervals[index, 0] <= candidate <= intervals[index, 1]:
                    reachable[start, end] = True
                    break
    return reachable
