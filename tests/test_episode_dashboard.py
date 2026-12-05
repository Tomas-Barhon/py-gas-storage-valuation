"""Human-mode trace is an observation of, not a change to, the rollout."""

from __future__ import annotations

import json
from typing import cast
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from py_gas_storage_valuation.data.storage import (
    GasStorage,
    StorageOperatingRights,
)
from py_gas_storage_valuation.envs.feasible_schedule import ScheduleDecision
from py_gas_storage_valuation.envs.gas_storage_env import GasStorageEnv
from py_gas_storage_valuation.prices.price_buffer import ForwardCurvePathBuffer
from py_gas_storage_valuation.visuals.dashboard import _display, advance_view
from py_gas_storage_valuation.visuals.trace import EpisodeStore


class OnePathBuffer:
    def __init__(self, path: np.ndarray):
        self.path = path

    def get_path(self) -> np.ndarray:
        return self.path.copy()


def _env(mode: str | None = None) -> GasStorageEnv:
    if mode == "human":
        pytest.importorskip("dash", reason="install the render extra")
        pytest.importorskip("plotly", reason="install the render extra")
    prices = np.zeros((12, 12, 2), dtype=np.float32)
    for t in range(12):
        prices[t, t:, 0] = 40 + t
        prices[t, t:, 1] = 41 + t
    rights = StorageOperatingRights(
        max_injection_mwh_per_day=6.0,
        max_withdrawal_mwh_per_day=6.0,
        injection_bin_upper_thresholds=np.array([0.5, 1.0]),
        withdrawal_bin_upper_thresholds=np.array([0.5, 1.0]),
        injection_rates=np.array([1.0, 0.5]),
        withdrawal_rates=np.array([0.5, 1.0]),
    )
    return GasStorageEnv(
        GasStorage(100.0, rights),
        cast(ForwardCurvePathBuffer, OnePathBuffer(prices)),
        injection_costs=0.1,
        withdrawal_costs=0.2,
        render_mode=mode,
    )


def test_human_trace_matches_headless_rewards_and_settlement_ledger() -> None:
    human, headless = _env("human"), _env()
    try:
        opening, _ = human.reset(options={"policy_label": "test policy"})
        baseline, _ = headless.reset()
        np.testing.assert_array_equal(opening, baseline)
        assert human._dashboard is not None
        assert human.dashboard_url is not None
        _, opening_episodes = human._dashboard.store.snapshot()
        assert opening_episodes[-1].decisions == ()
        assert opening_episodes[-1].policy_label == "test policy"
        # A browser can connect, and resetting does not wait for the browser.
        with urlopen(human.dashboard_url, timeout=5) as response:
            assert response.status == 200
            assert b"dash" in response.read().lower()
        actions = [
            np.array([1.0, -0.5] + [0.0] * 10, dtype=np.float32),
            np.array([0.0, -0.8] + [0.0] * 10, dtype=np.float32),
        ]
        for action in actions:
            actual = human.step(action)
            reference = headless.step(action)
            np.testing.assert_array_equal(actual[0], reference[0])
            assert actual[1] == reference[1]
            assert actual[2:4] == reference[2:4]
            for key in ("phys_cf", "costs", "futures_pnl"):
                assert actual[4][key] == reference[4][key]
            np.testing.assert_array_equal(
                actual[4]["schedule"], reference[4]["schedule"]
            )
        _, (episode,) = human._dashboard.store.snapshot()
        first, second = episode.decisions
        assert episode.status == "running"
        assert first.observed_curve_eur_mwh[0] == 40
        assert first.settlement_curve_eur_mwh[0] == 41
        assert first.physical_cash_eur == pytest.approx(
            -first.physical_flow_mwh * 41
        )
        assert first.futures_pnl_eur == 0  # newly opened futures
        assert first.ledger[0].cash_change_eur == first.physical_cash_eur
        assert first.executed_inventory_mwh == pytest.approx(
            first.inventory_after_mwh
        )
        assert first.feasible
        assert first.injection_attainable or first.withdrawal_attainable
        hedge_chart = _display(episode, 1)[2]
        np.testing.assert_allclose(
            hedge_chart.data[2].y,
            [max(q, 0) / 1000 for q in first.positions_after_mwh],
        )
        np.testing.assert_allclose(
            hedge_chart.data[3].y,
            [min(q, 0) / 1000 for q in first.positions_after_mwh],
        )
        assert hedge_chart.data[2].opacity == 0.4
        assert hedge_chart.data[3].opacity == 0.4
        hedge_table = _display(episode, 1)[4].children
        assert any(first.positions_after_mwh[1:])
        for month, row in enumerate(hedge_table.children[1:]):
            change = (
                first.positions_after_mwh[month]
                - first.positions_before_mwh[month]
            )
            delta_span = row.children[2].children
            assert delta_span.className == (
                "signed-positive"
                if change > 0
                else "signed-negative"
                if change < 0
                else "signed-neutral"
            )
        assert second.futures_pnl_eur == pytest.approx(
            sum(
                p * (s - first.settlement_curve_eur_mwh[m])
                for m, (p, s) in enumerate(
                    zip(
                        second.positions_before_mwh,
                        second.settlement_curve_eur_mwh,
                        strict=True,
                    )
                )
                if m >= 1
            ),
            abs=0.01,
        )
        for record in episode.decisions:
            assert record.reward_eur == pytest.approx(
                record.physical_cash_eur
                - record.costs_eur
                + record.futures_pnl_eur,
                abs=0.01,
            )
            pnl_change = record.pnl_after_eur - record.pnl_before_eur
            assert pnl_change == pytest.approx(record.reward_eur, abs=0.01)
            ledger_pnl = sum(item.pnl_eur for item in record.ledger)
            assert ledger_pnl == pytest.approx(record.reward_eur, abs=0.01)
    finally:
        url = human.dashboard_url
        human.close()
        headless.close()
        assert human.dashboard_url is None
        assert url is not None
        with pytest.raises(URLError):
            urlopen(url, timeout=1)


def test_browser_local_cursor_and_retained_episode_lifecycle() -> None:
    env = _env("human")
    try:
        env.reset()
        assert env._dashboard is not None
        action = np.zeros(12, dtype=np.float32)
        env.step(action)
        _, (first,) = env._dashboard.store.snapshot()
        tab_a = advance_view(None, first, "poll")
        tab_b = advance_view(None, first, "poll")
        assert tab_a["cursor"] == tab_b["cursor"] == 1
        tab_a = advance_view(tab_a, first, "cursor", slider_value=0)
        assert tab_a["cursor"] == 1 and not tab_a["follow"]
        assert tab_b["cursor"] == 1 and tab_b["follow"]
        env.step(action)
        _, (updated,) = env._dashboard.store.snapshot()
        assert first.decisions != updated.decisions  # immutable prior snapshot
        assert advance_view(tab_a, updated, "poll")["cursor"] == 1
        assert advance_view(tab_b, updated, "poll")["cursor"] == 2
        tab_a = advance_view(tab_a, updated, "follow", follow_value=True)
        assert tab_a["cursor"] == 2
        tab_a = advance_view(tab_a, updated, "play")
        assert tab_a["cursor"] == 1 and tab_a["playing"]
        tab_a = advance_view(tab_a, updated, "poll")
        assert tab_a["cursor"] == 2 and not tab_a["playing"]
        env.reset()  # interrupt previous episode; server stays alive
        _, episodes = env._dashboard.store.snapshot()
        assert len(episodes) == 2
        assert episodes[0].status == "interrupted"
        assert episodes[-1].episode_id != episodes[0].episode_id
        assert env.dashboard_url is not None
    finally:
        env.close()


def test_dash_http_callbacks_read_only_trace_and_render_figures() -> None:
    env = _env("human")
    try:
        env.reset()
        env.step(np.zeros(12, dtype=np.float32))
        url = env.dashboard_url
        assert url is not None
        with urlopen(url + "_dash-layout", timeout=5) as response:
            layout = json.load(response)
        assert "children" in layout["props"]
        grids = [
            child
            for child in layout["props"]["children"]
            if child["props"].get("className") == "grid"
        ]
        assert [
            section["props"]["children"]["props"]["id"]
            for section in grids[0]["props"]["children"]
        ] == ["flows", "inventory"]
        market_card = grids[1]["props"]["children"][0]
        assert market_card["props"]["children"]["props"]["id"] == "market"
        with urlopen(url + "_dash-dependencies", timeout=5) as response:
            dependencies = json.load(response)

        def invoke(dependency: dict, values: dict, changed: str) -> dict:
            outputs = [
                dict(zip(("id", "property"), name.split("."), strict=True))
                for name in dependency["output"].strip(".").split("...")
            ]
            payload = {
                "output": dependency["output"],
                "outputs": outputs,
                "inputs": [
                    {
                        **item,
                        "value": values.get(
                            f"{item['id']}.{item['property']}"
                        ),
                    }
                    for item in dependency["inputs"]
                ],
                "state": [
                    {**item, "value": values.get("view.data")}
                    for item in dependency["state"]
                ],
                "changedPropIds": [changed],
            }
            request = Request(
                url + "_dash-update-component",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=10) as response:
                assert response.status == 200
                return json.load(response)["response"]

        nav = next(d for d in dependencies if "view.data" in d["output"])
        result = invoke(
            nav,
            {
                "poll.n_intervals": 0,
                "cursor.value": 0,
                "follow.value": ["follow"],
            },
            "poll.n_intervals",
        )
        state = result["view"]["data"]
        assert state["cursor"] == 1
        assert result["cursor"]["min"] == 1
        draw = next(
            d for d in dependencies if "status.children" in d["output"]
        )
        result = invoke(draw, {"view.data": state}, "view.data")
        assert "Decision 1/1" in result["status"]["children"]
        assert result["inventory"]["figure"]["data"][0]["x"] == ["Decision 1"]
        assert result["flows"]["figure"]["data"][2]["opacity"] == 0.4
        assert result["rights"]["figure"]["data"]
        assert (
            result["rights"]["figure"]["layout"]["annotations"][0]["text"]
            == "Inventory before selected decision"
        )
        assert result["constraints"]["figure"]["data"]

        env.step(np.zeros(12, dtype=np.float32))
        next_view = invoke(
            nav,
            {
                "poll.n_intervals": 1,
                "cursor.value": 1,
                "follow.value": ["follow"],
                "view.data": state,
            },
            "poll.n_intervals",
        )["view"]["data"]
        assert next_view["cursor"] == 2
        result = invoke(draw, {"view.data": next_view}, "view.data")
        market = result["market"]["figure"]["data"]
        assert market[0]["x"] == ["Month 1"]
        assert market[0]["y"] == [41]
        assert "expired; not tradable" in market[0]["name"]
        assert market[-1]["x"][0] == "Month 2"
        assert "before action" in market[-1]["name"]
    finally:
        env.close()


def test_standalone_ledger_preserves_opening_pnl_and_cash_units() -> None:
    rights = StorageOperatingRights(
        max_injection_mwh_per_day=2650.0,
        max_withdrawal_mwh_per_day=3250.0,
        injection_bin_upper_thresholds=np.array([1.0]),
        withdrawal_bin_upper_thresholds=np.array([1.0]),
        injection_rates=np.array([1.0]),
        withdrawal_rates=np.array([1.0]),
    )
    store = EpisodeStore()
    opening = np.zeros(28, dtype=np.float32)
    opening[2:4] = (62_000, 100_000)
    opening[4:16] = 34.0
    closing = opening.copy()
    closing[2:4] = (47_000, 610_000)
    store.start_episode(
        opening_observation=opening,
        capacity=250_000,
        rights=rights,
        n_months=12,
    )
    schedule = np.zeros(12)
    schedule[0] = -15_000
    record = store.record_step(
        observation_before=opening,
        observation_after=closing,
        action=np.zeros(12, dtype=np.float32),
        decision=ScheduleDecision(
            inventory_before=62_000,
            requested_inventory=47_000,
            selected_inventory=47_000,
            injection_attainable=((62_000, 62_000),),
            withdrawal_attainable=((47_000, 62_000),),
            attainable=((47_000, 62_000),),
            terminal_reachable=((0, 250_000),),
            feasible=((47_000, 62_000),),
        ),
        settlement_curve=np.full(12, 34.0),
        schedule=schedule,
        physical_cash=510_000,
        costs=0.0,
        futures_pnl=0.0,
        reward=510_000,
        terminated=False,
        truncated=False,
    )
    assert record.inventory_before_mwh == 62_000
    assert record.inventory_after_mwh == 47_000
    assert record.pnl_before_eur == 100_000
    assert record.pnl_after_eur == 610_000
    assert record.ledger[0].cash_change_eur == 510_000
    assert record.ledger[0].quantity_mwh == -15_000
    assert record.ledger[0].price_eur_mwh == 34
