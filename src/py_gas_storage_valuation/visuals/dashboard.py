"""Optional, environment-owned dashboard for one operator-visible rollout.

The environment publishes transitions; this module owns retention, HTTP and
the browser cursor. No callback reads the environment or the price simulator.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from threading import Thread
from typing import Any

from py_gas_storage_valuation.visuals.trace import (
    DecisionRecord,
    EpisodeStore,
    EpisodeTrace,
)


def _dashboard_dependencies() -> None:
    try:
        import_module("dash")
        import_module("plotly.graph_objects")
    except ImportError as exc:
        raise ImportError(
            "Human rendering requires Dash and Plotly. Install with "
            "`uv sync --extra render`."
        ) from exc


def advance_view(
    view: dict[str, Any] | None,
    episode: EpisodeTrace,
    event: str | None,
    *,
    slider_value: int | None = None,
    follow_value: bool | None = None,
) -> dict[str, Any]:
    """Advance a browser-local cursor; never advance the environment."""
    state = dict(view or {})
    previous_episode = state.get("episode")
    cursor = int(state.get("cursor", 0))
    follow = bool(state.get("follow", True))
    playing = bool(state.get("playing", False))
    last = len(episode.decisions)
    first = 1 if last else 0
    if previous_episode != episode.episode_id:
        cursor, follow, playing = last, True, False
    elif event == "cursor" and slider_value is not None:
        if int(slider_value) != cursor:
            cursor, follow, playing = int(slider_value), False, False
    elif event == "previous":
        cursor, follow, playing = max(cursor - 1, first), False, False
    elif event == "next":
        cursor, follow, playing = min(cursor + 1, last), False, False
    elif event == "play":
        if not playing and cursor == last and last > 1:
            cursor = first
        playing, follow = (not playing and last > 1), False
    elif event == "follow":
        follow = bool(follow_value)
        playing = False
        if follow:
            cursor = last
    elif event == "poll":
        if follow:
            cursor = last
        elif playing:
            cursor = min(cursor + 1, last)
            if cursor == last:
                playing = False
    cursor = min(max(cursor, first), last)
    return {
        "episode": episode.episode_id,
        "cursor": cursor,
        "follow": follow,
        "playing": playing,
    }


def _limiting_reason(record: DecisionRecord) -> str:
    requested = record.requested_inventory_mwh
    selected = record.executed_inventory_mwh
    tolerance = 1e-6 * max(1.0, abs(requested))
    if abs(requested - selected) <= tolerance:
        return "No projection; requested inventory is feasible."
    if any(a <= requested <= b for a, b in record.attainable):
        return "Projected to terminal-feasible inventory."
    return "Projected across a gap in attainable inventory."


def _signed_text(value: float, *, position_change: bool = False) -> Any:
    from dash import html

    meaning = "increase" if position_change else "gain"
    if value < 0:
        meaning = "decrease" if position_change else "loss"
    return html.Span(
        f"{value:+,.2f}" if not position_change else f"{value:+,.0f}",
        className=(
            "signed-positive"
            if value > 0
            else "signed-negative"
            if value < 0
            else "signed-neutral"
        ),
        title=meaning if value else "unchanged",
    )


def _table(headers: list[str], rows: list[list[Any]]) -> Any:
    from dash import html

    return html.Div(
        html.Table(
            [html.Thead(html.Tr([html.Th(h) for h in headers]))]
            + [html.Tr([html.Td(c) for c in row]) for row in rows]
        ),
        className="ledger-scroll",
    )


def _display(episode: EpisodeTrace, cursor: int) -> tuple[Any, ...]:
    """Build figures from a single immutable snapshot, outside its lock."""
    import plotly.graph_objects as go
    from dash import html

    records = episode.decisions[:cursor]
    selected = records[-1] if records else None
    labels = [f"Decision {r.index + 1}" for r in records]
    inventories = [r.inventory_after_mwh for r in records]
    cumulative = [r.pnl_after_eur for r in records]
    inventory = go.Figure()
    inventory.add_scatter(
        x=labels,
        y=[v / 1000 for v in inventories],
        mode="lines+markers",
        line={"color": "#182a55", "shape": "hv"},
        name="Inventory (GWh)",
    )
    inventory.add_scatter(
        x=labels,
        y=[episode.capacity_mwh / 1000] * len(records),
        mode="lines",
        line={"color": "#768497", "dash": "dash"},
        name="Capacity (GWh)",
    )
    inventory.update_layout(
        title="Inventory after each decision",
        xaxis_title="Decision",
        yaxis_title="GWh",
        margin={"t": 50, "b": 40, "l": 65, "r": 20},
        template="plotly_white",
    )
    flows = go.Figure()
    delivery = episode.delivery_ids
    flows.add_bar(
        x=delivery[:cursor],
        y=[max(r.physical_flow_mwh, 0) / 1000 for r in records],
        marker_color="#137c80",
        name="Physical injection (+)",
    )
    flows.add_bar(
        x=delivery[:cursor],
        y=[min(r.physical_flow_mwh, 0) / 1000 for r in records],
        marker_color="#db712e",
        name="Physical withdrawal (−)",
    )
    if selected is not None:
        positions = selected.positions_after_mwh
        flows.add_bar(
            x=delivery,
            y=[max(q, 0) / 1000 for q in positions],
            marker_color="#6555a7",
            opacity=0.4,
            name="Outstanding long futures (+)",
        )
        flows.add_bar(
            x=delivery,
            y=[min(q, 0) / 1000 for q in positions],
            marker_color="#4081b3",
            opacity=0.4,
            name="Outstanding short futures (−)",
        )
    flows.update_layout(
        title="Executed flows and outstanding futures · selected decision",
        xaxis_title="Delivery month (model index)",
        yaxis_title="GWh",
        barmode="group",
        margin={"t": 50, "b": 40, "l": 65, "r": 20},
        template="plotly_white",
    )
    market = go.Figure()
    if selected is None:
        current_index = 0
        current_curve = episode.opening_observation[
            4 : 4 + len(episode.delivery_ids)
        ]
    else:
        current_index = selected.index
        current_curve = selected.observed_curve_eur_mwh
        if selected.index:
            market.add_scatter(
                x=episode.delivery_ids[: selected.index],
                y=[
                    episode.decisions[m].settlement_curve_eur_mwh[m]
                    for m in range(selected.index)
                ],
                mode="lines+markers",
                name="Archived final settlement (expired; not tradable)",
                line={"color": "#20252b"},
            )
        market.add_scatter(
            x=episode.delivery_ids[selected.index :],
            y=selected.settlement_curve_eur_mwh[selected.index :],
            mode="lines+markers",
            name="Decision-day settlement (revealed after action)",
            line={"color": "#db712e", "dash": "dash"},
        )
    market.add_scatter(
        x=episode.delivery_ids[current_index:],
        y=current_curve[current_index:],
        mode="lines+markers",
        name="Live observation available before action",
        line={"color": "#182a55"},
    )
    market.update_layout(
        title="Forward prices · archived and live fixed-delivery contracts",
        xaxis_title="Delivery month (model index)",
        yaxis_title="EUR/MWh",
        margin={"t": 50, "b": 60, "l": 65, "r": 20},
        template="plotly_white",
    )
    pnl = go.Figure()
    pnl.add_scatter(
        x=labels,
        y=cumulative,
        mode="lines+markers",
        name="Cumulative model P&L (€)",
        line={"color": "#182a55"},
    )
    pnl.update_layout(
        title="Cumulative model P&L after each decision",
        xaxis_title="Decision",
        yaxis_title="EUR",
        margin={"t": 50, "b": 40, "l": 65, "r": 20},
        template="plotly_white",
    )
    rights_chart = go.Figure()
    for label, bins, nominal, color, dash in (
        (
            "Injection",
            episode.injection_bins,
            episode.max_injection_mwh_per_day,
            "#137c80",
            "solid",
        ),
        (
            "Withdrawal",
            episode.withdrawal_bins,
            episode.max_withdrawal_mwh_per_day,
            "#db712e",
            "dash",
        ),
    ):
        x: list[float] = []
        y: list[float] = []
        lower = 0.0
        for upper, fraction in bins:
            x.extend((lower * 100, upper * 100))
            y.extend((nominal * fraction, nominal * fraction))
            lower = upper
        rights_chart.add_scatter(
            x=x,
            y=y,
            mode="lines",
            line={"color": color, "dash": dash},
            name=f"{label} max MWh/day",
        )
    inventory_fraction = (
        selected.inventory_before_mwh
        if selected is not None
        else episode.opening_inventory_mwh
    ) / episode.capacity_mwh
    rights_chart.add_vline(
        x=inventory_fraction * 100,
        line_color="#182a55",
        annotation_text="Inventory before selected decision",
    )
    rights_chart.update_layout(
        title="Stepwise daily rights · before this decision",
        xaxis_title="Inventory (% of capacity)",
        yaxis_title="Nominal MWh/day",
        margin={"t": 50, "b": 40, "l": 65, "r": 20},
        template="plotly_white",
    )
    constraints = go.Figure()
    if selected is not None:
        for label, intervals, row, color, dash in (
            (
                "Injection-only",
                selected.injection_attainable,
                0,
                "#137c80",
                "solid",
            ),
            (
                "Withdrawal-only",
                selected.withdrawal_attainable,
                1,
                "#db712e",
                "dash",
            ),
            ("Union (merged)", selected.attainable, 2, "#182a55", "solid"),
            (
                "Backward terminal set",
                selected.terminal_reachable,
                3,
                "#768497",
                "dash",
            ),
            ("Intersection", selected.feasible, 4, "#20805c", "solid"),
        ):
            for lower, upper in intervals:
                constraints.add_scatter(
                    x=[lower / 1000, upper / 1000],
                    y=[row, row],
                    mode="lines+markers",
                    line={"color": color, "width": 5, "dash": dash},
                    marker={"size": 6},
                    name=label,
                    showlegend=False,
                    hovertemplate=f"{label}: %{{x:.2f}} GWh<extra></extra>",
                )
        constraints.add_vline(
            x=selected.requested_inventory_mwh / 1000,
            line_color="#db712e",
            line_dash="dash",
            annotation_text="Requested",
        )
        constraints.add_vline(
            x=selected.executed_inventory_mwh / 1000,
            line_color="#20805c",
            annotation_text="Projected",
            annotation_position="bottom right",
        )
    constraints.update_layout(
        title="No-reversal monthly intervals → merge → terminal projection",
        xaxis_title="End inventory (GWh)",
        yaxis={
            "tickvals": list(range(5)),
            "ticktext": [
                "Injection-only",
                "Withdrawal-only",
                "Merged union",
                "Backward set",
                "Feasible intersection",
            ],
            "range": [4.5, -0.5],
        },
        margin={"t": 50, "b": 40, "l": 170, "r": 20},
        template="plotly_white",
    )
    if selected is None:
        summary = html.P("Waiting for Decision 1.")
        hedges = html.P("No hedge positions yet.")
        ledger = html.P("No completed decisions yet.")
    else:
        requested_gwh = selected.requested_inventory_mwh / 1000
        executed_gwh = selected.executed_inventory_mwh / 1000
        summary = html.Div(
            [
                html.Div(
                    [
                        html.Div(
                            [
                                html.Small("Action multiplier"),
                                html.Strong(
                                    f"{selected.action[selected.index]:+.3f}"
                                ),
                            ],
                            className="decision-metric",
                        ),
                        html.Div(
                            [
                                html.Small("Requested end inventory"),
                                html.Strong(f"{requested_gwh:,.2f} GWh"),
                            ],
                            className="decision-metric",
                        ),
                        html.Div(
                            [
                                html.Small("Feasible end inventory"),
                                html.Strong(f"{executed_gwh:,.2f} GWh"),
                            ],
                            className="decision-metric",
                        ),
                    ],
                    className="decision-metrics",
                ),
                html.P(
                    _limiting_reason(selected), className="decision-reason"
                ),
                html.P(
                    "Daily stepped rights → injection-only / withdrawal-only "
                    "monthly intervals → merged union → terminal-feasible "
                    "intersection → nearest feasible inventory. "
                    "Daily flow does not reverse within a month.",
                    className="decision-method",
                ),
            ],
            className="decoder-explanation",
        )
        hedge_rows = []
        for m in range(selected.index, len(episode.delivery_ids)):
            change = (
                selected.positions_after_mwh[m]
                - selected.positions_before_mwh[m]
            )
            hedge_rows.append(
                [
                    episode.delivery_ids[m],
                    f"{selected.positions_before_mwh[m]:+,.0f}",
                    _signed_text(change, position_change=True),
                    f"{selected.positions_after_mwh[m]:+,.0f}",
                ]
            )
        hedges = _table(
            ["Delivery", "Opening MWh", "Position Δ MWh", "Closing MWh"],
            hedge_rows,
        )
        ledger = html.Div(
            [
                html.P(
                    f"Decision reward €{selected.reward_eur:+,.2f} = "
                    f"physical cash €{selected.physical_cash_eur:+,.2f} "
                    f"− costs €{selected.costs_eur:,.2f} "
                    f"+ held-futures MTM €{selected.futures_pnl_eur:+,.2f}."
                ),
                _table(
                    [
                        "Event / booking decision",
                        "Delivery",
                        "Quantity MWh",
                        "Price / Δprice EUR/MWh",
                        "Cash €",
                        "P&L €",
                    ],
                    [
                        [
                            f"{entry.event} · {selected.index + 1}",
                            entry.contract or "—",
                            (
                                "—"
                                if entry.quantity_mwh is None
                                else f"{entry.quantity_mwh:+,.0f}"
                            ),
                            (
                                "—"
                                if entry.price_eur_mwh is None
                                else f"{entry.price_eur_mwh:+,.3f}"
                            ),
                            (
                                "—"
                                if entry.cash_change_eur is None
                                else f"{entry.cash_change_eur:+,.2f}"
                            ),
                            _signed_text(entry.pnl_eur),
                        ]
                        for entry in selected.ledger
                    ],
                ),
                html.P(
                    "Position Δ: green increases signed exposure, red "
                    "decreases it. P&L colors indicate gain or loss. "
                    "Futures MTM is model P&L, not an asserted cash transfer."
                ),
            ]
        )
    return (
        summary,
        inventory,
        flows,
        market,
        hedges,
        pnl,
        ledger,
        rights_chart,
        constraints,
    )


class EpisodeDashboard:
    """Retain traces and own a stoppable loopback Dash server."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        retention: int = 2,
    ):
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Dashboard host must be a loopback address.")
        if not isinstance(port, int) or not 0 <= port <= 65535:
            raise ValueError(
                "Dashboard port must be an integer in [0, 65535]."
            )
        _dashboard_dependencies()
        self.store = EpisodeStore(retention)
        self._host = host
        self._port = port
        self._server: Any = None
        self._thread: Thread | None = None
        self._url: str | None = None

    @property
    def url(self) -> str | None:
        return self._url

    def start_episode(self, **kwargs: Any) -> None:
        self.store.start_episode(**kwargs)
        if self._server is None:
            self._start_server()

    def record_step(self, **kwargs: Any) -> None:
        self.store.record_step(**kwargs)

    def render(self) -> None:
        # start_episode and record_step have already published the snapshot.
        return None

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            if self._thread is not None:
                self._thread.join(timeout=5)
                if self._thread.is_alive():
                    raise RuntimeError("Dashboard server did not stop.")
            self._server.server_close()
            self._server = None
            self._thread = None
            self._url = None
        self.store.clear()

    def _start_server(self) -> None:
        from werkzeug.serving import make_server

        app = self._make_app()
        server = make_server(self._host, self._port, app.server, threaded=True)
        self._server = server
        display_host = f"[{self._host}]" if ":" in self._host else self._host
        self._url = f"http://{display_host}:{server.port}/"
        self._thread = Thread(target=server.serve_forever, daemon=True)
        self._thread.start()

    def _make_app(self) -> Any:
        from dash import Dash, Input, Output, State, ctx, dcc, html

        app = Dash(
            __name__,
            assets_folder=str(Path(__file__).parent / "assets"),
        )
        app.layout = html.Main(
            [
                html.Header(
                    [
                        html.H1("Gas storage · episode replay"),
                        html.P(
                            "Operator view · synthetic decision indices · "
                            "volumes in MWh/GWh · prices in EUR/MWh"
                        ),
                        html.Div(id="status"),
                    ]
                ),
                dcc.Store(id="view", storage_type="memory"),
                dcc.Interval(id="poll", interval=850, n_intervals=0),
                html.Div(
                    [
                        dcc.Dropdown(id="episode", clearable=False),
                        html.Button("Previous", id="previous"),
                        html.Button("Next", id="next"),
                        html.Button("Play", id="play"),
                        dcc.Checklist(
                            options=[
                                {"label": "Follow live", "value": "follow"}
                            ],
                            value=["follow"],
                            id="follow",
                        ),
                    ],
                    className="controls",
                ),
                dcc.Slider(id="cursor", min=0, max=0, value=0, step=1),
                html.Div(
                    [
                        html.Section(dcc.Graph(id="flows"), className="card"),
                        html.Section(
                            dcc.Graph(id="inventory"), className="card"
                        ),
                    ],
                    className="grid",
                ),
                html.Div(
                    [
                        html.Section(dcc.Graph(id="market"), className="card"),
                        html.Section(
                            [
                                html.H2("Hedge positions by delivery"),
                                html.Div(id="hedges"),
                            ],
                            className="card",
                        ),
                    ],
                    className="grid",
                ),
                html.Div(
                    [
                        html.Section(dcc.Graph(id="rights"), className="card"),
                        html.Section(
                            dcc.Graph(id="constraints"), className="card"
                        ),
                    ],
                    className="grid",
                ),
                html.Section(
                    [
                        html.H2("How this decision was decoded"),
                        html.Div(id="summary"),
                    ],
                    className="card",
                ),
                html.Section(dcc.Graph(id="pnl"), className="card"),
                html.Section(
                    [html.H2("Decision reward ledger"), html.Div(id="ledger")],
                    className="card",
                ),
            ]
        )

        @app.callback(
            Output("view", "data"),
            Output("cursor", "value"),
            Output("cursor", "max"),
            Output("cursor", "min"),
            Output("cursor", "disabled"),
            Output("episode", "options"),
            Output("episode", "value"),
            Output("follow", "value"),
            Output("play", "children"),
            Output("previous", "disabled"),
            Output("next", "disabled"),
            Input("poll", "n_intervals"),
            Input("cursor", "value"),
            Input("episode", "value"),
            Input("previous", "n_clicks"),
            Input("next", "n_clicks"),
            Input("play", "n_clicks"),
            Input("follow", "value"),
            State("view", "data"),
        )
        def navigate(
            _poll: int,
            slider: int,
            episode_id: int | None,
            _previous: int,
            _next: int,
            _play: int,
            following: list[str],
            view: dict[str, Any] | None,
        ) -> tuple[Any, ...]:
            revision, episodes = self.store.snapshot()
            if not episodes:
                return (
                    None,
                    0,
                    0,
                    0,
                    True,
                    [],
                    None,
                    ["follow"],
                    "Play",
                    True,
                    True,
                )
            event = ctx.triggered_id
            chosen_id = (
                episode_id
                if event == "episode"
                else (view or {}).get("episode")
            )
            if event == "poll" and (view or {}).get("follow", True):
                chosen_id = episodes[-1].episode_id
            selected = next(
                (e for e in episodes if e.episode_id == chosen_id),
                episodes[-1],
            )
            state = advance_view(
                view,
                selected,
                "cursor" if event == "cursor" else event or "poll",
                slider_value=slider,
                follow_value="follow" in (following or []),
            )
            if event == "episode" and selected != episodes[-1]:
                state["follow"] = False
            state["revision"] = revision
            if state == view:
                from dash import no_update

                return (no_update,) * 11
            options = [
                {
                    "label": (
                        f"Episode {e.episode_id} · "
                        f"{e.policy_label or 'policy unspecified'} · "
                        f"{e.scenario_id or 'scenario unspecified'}"
                    ),
                    "value": e.episode_id,
                }
                for e in episodes
            ]
            last = len(selected.decisions)
            return (
                state,
                state["cursor"],
                last,
                1 if last else 0,
                last == 0,
                options,
                selected.episode_id,
                ["follow"] if state["follow"] else [],
                "Pause" if state["playing"] else "Play",
                state["cursor"] <= 1,
                state["cursor"] == last,
            )

        @app.callback(
            Output("status", "children"),
            Output("summary", "children"),
            Output("inventory", "figure"),
            Output("flows", "figure"),
            Output("market", "figure"),
            Output("hedges", "children"),
            Output("pnl", "figure"),
            Output("ledger", "children"),
            Output("rights", "figure"),
            Output("constraints", "figure"),
            Input("view", "data"),
        )
        def draw(view: dict[str, Any] | None) -> tuple[Any, ...]:
            _, episodes = self.store.snapshot()
            selected = next(
                (
                    e
                    for e in episodes
                    if e.episode_id == (view or {}).get("episode")
                ),
                None,
            )
            if selected is None:
                from plotly.graph_objects import Figure

                return (
                    "No episode",
                    "Awaiting reset",
                    Figure(),
                    Figure(),
                    Figure(),
                    "",
                    Figure(),
                    "",
                    Figure(),
                    Figure(),
                )
            last = len(selected.decisions)
            cursor = min(
                max(int((view or {}).get("cursor", 0)), 1 if last else 0),
                last,
            )
            result = _display(selected, cursor)
            position = (
                f"Decision {cursor}/{last}"
                if cursor
                else "Awaiting Decision 1"
            )
            status = (
                f"Episode {selected.episode_id} · {selected.status} · "
                f"{position}"
            )
            return status, *result

        return app
