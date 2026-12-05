# Gas Storage Valuation

Reinforcement learning environment for gas storage valuation using
Stable-Baselines3 and Gymnasium.

## Setup

```bash
uv sync
```

## Running the project

```bash
uv run python main.py
```

## Inspecting a saved policy

Install the optional browser renderer, then launch a **separate** single-policy
evaluation (this does not train the agent):

```bash
uv sync --extra render
.venv/bin/python -B inspect_episode.py run_logs/sac_gas_storage/RUN_ID/best_model.zip
```

Replace `RUN_ID` with the timestamped training run directory. Open the printed
`http://127.0.0.1:PORT/` address. The replay shows the
policy-visible forward curve, decision-day settlement revealed after the
action, the decoder's directional/merged inventory intervals, hedges, and a
signed reward ledger. Scrubbing, playback and live follow are local to each
browser tab; the environment only publishes completed decisions. Press Enter
in the terminal to stop the server. `--episodes 2 --pace 0.2` retains the last
two episodes; `--no-wait` exits after evaluation.

The dashboard reports cumulative **model P&L**, not an unmodeled bank balance.
Its month labels are model indices because simulated paths do not yet provide
calendar dates or scenario IDs.

## Tests

```bash
uv run python -m pytest
```

For the optional browser-renderer tests, run
`uv run --extra render python -m pytest`.

## Linting & Formatting

```bash
uv run ruff check .       # Lint
uv run ruff format .      # Format
```

## Type checking

```bash
uv run ty check
```

## Pre-commit

```bash
uv run pre-commit install
```

This runs ruff lint, ruff format, ty, and pytest on every commit.
