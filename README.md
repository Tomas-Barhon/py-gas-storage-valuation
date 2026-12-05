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

By default SAC uses the original raw observations and EUR rewards. For a
controlled ablation, add `--scale-observations` to scale the network's
inventory, P&L, price, and position inputs without changing the environment;
add `--scale-rewards` separately to train on EUR per MWh of capacity. The
episode log, evaluation callbacks, and final value stay in raw EUR. Supply the
same `--seed` to draw matched training and evaluation price paths across
runs. Observation scaling is saved in each policy checkpoint; reward scaling
is only applied to the training vectorized environment.

For a short diagnostic run with both scales and more SAC updates per
vectorized step:

```bash
.venv/bin/python -B main.py --timesteps 32768 --num-envs 32 --scale-observations --scale-rewards --gradient-steps 4 --device cpu --seed 42 --final-eval-episodes 128
```

`--gradient-steps` counts updates after collecting `--num-envs` transitions;
its default is 1. `--learning-starts` controls the initial random-action
transitions (default 100). A test with 64 environments, 2 gradient steps and
1,024 warm-up transitions performed poorly despite falling critic loss: the
actor saturated and its automatic entropy coefficient rose dramatically.
These settings are not the defaults. The default remains 128 environments,
1 update per vectorized step, with raw observations and EUR rewards. A short
run checks learning dynamics, not the storage's final value.

For a longer run with a fixed simulator/training seed and a manageable final
evaluation:

```bash
.venv/bin/python -B main.py --timesteps 1000000 --eval-freq 20000 --seed 42 --final-eval-episodes 256
```

`--device cpu` reproduces the short diagnostics; the normal default remains
`auto`. The best checkpoint is selected using fresh evaluation paths, and its
final value should also be checked against rolling intrinsic on paired paths.

## Schedule decoder backend

Training, evaluation, and inspection use the compiled Numba interval decoder
by default. Pass `--decoder-backend python` to `main.py`, `compare_agents.py`,
or `inspect_episode.py` to run the original Python decoder on the same
storage rights and price paths. Code using `GasStorageEnv` directly can select
`decoder_backend="python"` or `decoder_backend="numba"`; the rolling-intrinsic
agent accepts the same keyword. The first call to the compiled backend may
include compilation time; compare speeds only after both backends have warmed
up. The dashboard's interval diagnostics and the physical/P&L results follow
the selected decoder backend.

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

## Rolling intrinsic baseline

Compare a saved SAC policy with a rolling-intrinsic policy on the **same** fresh
price paths and auction storage rights:

```bash
.venv/bin/python -B compare_agents.py run_logs/sac_gas_storage/RUN_ID/best_model.zip --episodes 32
```

Both policies act once per month. Rolling intrinsic re-optimizes on the
previous-close forward curve visible in the observation; the simulator only
reveals the decision-day settlement afterward. It plans feasible month-end
inventories using the decoder's daily stepped-rights reachability, then sends
monthly actions to the same environment and hedge/P&L accounting as SAC.
Its inventory optimization is **grid-approximate**, not a continuous MILP
optimum: the default 501 points mean 500 MWh increments at 250,000 MWh
capacity. Future hedge flows may be projected by the environment's decoder
at rights-bin boundaries because actions are float32; the current month's
physical flow is checked against the plan, and the policy re-optimizes next
month. Use `--grid-points 1001` to check resolution sensitivity. The runner
prints each policy's realized mean EUR/MWh of capacity and the paired
difference; increase `--episodes` for a more precise comparison.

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
