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

PPO is the default, with a 3e-4 learning rate, 24 steps per environment per
rollout, 256-sample minibatches, 10 training epochs, entropy coefficient 0.01,
and both observation and training-reward scaling enabled. Observation scaling
normalizes the network's inventory, P&L, price, and position inputs without
changing the environment; reward scaling trains on EUR per MWh of capacity.
Episode logs, evaluation callbacks, and the final value remain in raw EUR
before the final capacity normalization. Supply the same `--seed` to draw
matched training and evaluation price paths across runs. Observation scaling
is saved in the checkpoint; reward scaling is only applied to the training
vectorized environment. Use `--no-scale-observations` and/or
`--no-scale-rewards` for ablations. `--algorithm sac` retains the earlier raw
scales and 1e-4 learning-rate default unless explicitly overridden.

For a short diagnostic PPO run:

```bash
uv run python -B main.py --timesteps 32768 --num-envs 32 --device cpu --seed 42 --final-eval-episodes 128
```

The shared defaults are 32 environments, a 100,000-path price buffer, and 3
million training transitions. A short run checks learning dynamics, not the
storage's final value.

For a longer run with a fixed simulator/training seed and a manageable final
evaluation:

```bash
uv run python -B main.py --timesteps 1000000 --eval-freq 20000 --seed 42 --final-eval-episodes 256
```

PPO defaults to CPU for its MLP policy; SAC retains `auto`. Override with
`--device` when needed. `--learning-rate` and `--gamma` apply to either
algorithm. PPO also accepts `--ppo-n-steps`, `--ppo-ent-coef`,
`--ppo-batch-size`, and `--ppo-n-epochs`; SAC uses `--gradient-steps` and
`--learning-starts`. The best checkpoint is selected using fresh evaluation
paths, and its final value should also be
checked against rolling intrinsic on paired paths. TensorBoard shows
`eval/mean_reward` in raw EUR and `eval/mean_reward_eur_per_mwh_capacity` in
EUR per MWh of working-gas capacity; the latter is the directly comparable
storage valuation scale.

## Parallel training grid

The default sweep extends training to **1 million transitions** for nine PPO
configurations around the best 500k-step batch-128 setting (3e-4 learning
rate, 24 rollout steps, 10 epochs, 0.01 entropy coefficient). Each variant
changes only one setting: learning rate (2e-4 or 4e-4), rollout length (48),
epochs (15), entropy coefficient (0, 0.003, or 0.03), or batch size (256 as a
control). Gamma remains 1.0, with both observation and reward scaling enabled:

```bash
uv run bash run_training_grid.sh --list
MAX_PARALLEL=3 uv run bash run_training_grid.sh
```

This creates one `run_logs/ppo_tuning/TIMESTAMP/` experiment directory
containing `manifest.tsv`, `status.tsv`, and one subdirectory per job with
`console.log`, `best_model.zip`, `evaluations.npz`, and TensorBoard events.
The launcher pins each job to a distinct physical CPU core, limits numerical
libraries to one thread, and runs three jobs at once by default to limit RAM
use. It syncs dependencies once, then uses `uv run --no-sync` for concurrent
jobs and TensorBoard so they do not modify the environment while training.
Increase `MAX_PARALLEL` only after checking memory consumption (maximum
14 physical cores on this machine); `RUN_ROOT=...` sets an alternative new
experiment directory. `--list` prints the planned jobs without training or
creating a run directory.
The default extended grid uses **1,000,000 transitions and 512 final episodes**,
seed 42, and 256 fresh callback episodes every 50,000 transitions.
`GRID_STAGE=initial` reproduces the earlier 11-job PPO sweep (500,000
transitions and 256 final episodes). The preceding 20-job mixed grid is
retained under `run_logs/training_grid/`; neither PPO sweep launches SAC jobs.
Callback peaks share the same evaluation RNG across jobs, so choose a shortlist
using the independent final evaluations. Compare the shortlist against rolling
intrinsic on the **same new paired paths**, preferably across more than one training
seed before claiming a ranking.

The launcher prints the exact log root. To compare the nine extended runs while
training:

```bash
uv run --no-sync tensorboard --logdir run_logs/ppo_tuning/TIMESTAMP
```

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

Launch a **separate** single-policy evaluation with the optional browser
renderer (this does not train the agent):

```bash
uv run --extra render python -B inspect_episode.py run_logs/ppo_tuning/RUN_ID/ppo_long_batch128/best_model.zip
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

Compare a saved PPO policy with rolling intrinsic on the **same** fresh price
paths and auction storage rights:

```bash
uv run python -B compare_agents.py run_logs/ppo_tuning/RUN_ID/ppo_long_batch128/best_model.zip --episodes 1024 --seed 20261208
```

PPO is the default for comparison and inspection. Pass `--algorithm sac` for
older SAC checkpoints; supply the same independent `--seed` to compare
different checkpoints on the same simulated price paths.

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
