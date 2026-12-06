"""Compare saved RL and monthly rolling intrinsic on identical fresh paths."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, cast

import numpy as np
import yaml
from stable_baselines3 import PPO, SAC

from main import auction_storage_kwargs
from py_gas_storage_valuation.agents.rolling_intrinsic import (
    RollingIntrinsicAgent,
)
from py_gas_storage_valuation.data.storage import GasStorage
from py_gas_storage_valuation.envs.feasible_schedule import DecoderBackend
from py_gas_storage_valuation.envs.gas_storage_env import GasStorageEnv
from py_gas_storage_valuation.prices.models import TwoFactorBaseModel
from py_gas_storage_valuation.prices.price_buffer import ForwardCurvePathBuffer


class MonthlyPolicy(Protocol):
    def predict(
        self, observation: np.ndarray, *, deterministic: bool = True
    ) -> tuple[np.ndarray, Any]: ...


class _CurrentPath:
    """Hand each environment its own copy of the same simulated path."""

    path: np.ndarray | None = None

    def get_path(self) -> np.ndarray:
        if self.path is None:
            raise RuntimeError("No comparison path is set.")
        return self.path.copy()


def compare_paths(
    paths: ForwardCurvePathBuffer,
    policy: MonthlyPolicy,
    intrinsic: MonthlyPolicy,
    storage_kwargs: dict,
    *,
    episodes: int,
    injection_costs: float = 0.0,
    withdrawal_costs: float = 0.0,
    decoder_backend: DecoderBackend = "numba",
) -> np.ndarray:
    """Return paired realized episode P&Ls (policy, intrinsic) in EUR.

    Both environments get the same path; policies see only their own current
    observation. The environments perform the same monthly settlements,
    futures MTM, and physical inventory updates for both policies.
    """
    if episodes <= 0:
        raise ValueError("Number of episodes must be positive.")
    first, second = _CurrentPath(), _CurrentPath()
    environments = (
        GasStorageEnv(
            GasStorage(**storage_kwargs),
            cast(ForwardCurvePathBuffer, first),
            injection_costs=injection_costs,
            withdrawal_costs=withdrawal_costs,
            decoder_backend=decoder_backend,
        ),
        GasStorageEnv(
            GasStorage(**storage_kwargs),
            cast(ForwardCurvePathBuffer, second),
            injection_costs=injection_costs,
            withdrawal_costs=withdrawal_costs,
            decoder_backend=decoder_backend,
        ),
    )
    results = np.zeros((episodes, 2), dtype=np.float64)
    try:
        for episode in range(episodes):
            path = paths.get_path()
            first.path = second.path = path
            for index, (env, acting_policy) in enumerate(
                zip(environments, (policy, intrinsic), strict=True)
            ):
                observation, _ = env.reset()
                done = False
                while not done:
                    action, _ = acting_policy.predict(
                        observation, deterministic=True
                    )
                    observation, _, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                results[episode, index] = env.accumulated_pnl
    finally:
        for env in environments:
            env.close()
    return results


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--algorithm", choices=("sac", "ppo"), default="ppo")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--parameters",
        type=Path,
        default=Path("configs/forward_model_params.yaml"),
    )
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--grid-points", type=int, default=501)
    parser.add_argument("--buffer-size", type=int, default=128)
    parser.add_argument("--injection-costs", type=float, default=0.0)
    parser.add_argument("--withdrawal-costs", type=float, default=0.0)
    parser.add_argument(
        "--decoder-backend", choices=("numba", "python"), default="numba"
    )
    args = parser.parse_args(argv)
    if args.episodes <= 0 or args.buffer_size <= 0 or args.grid_points < 2:
        parser.error("episodes and buffer size must be positive; grid >= 2")
    config = yaml.safe_load(args.parameters.read_text(encoding="utf-8"))
    if config["model"] != "two_factor":
        raise ValueError(f"Unknown forward model: {config['model']}")

    storage_kwargs = auction_storage_kwargs()
    price_buffer = ForwardCurvePathBuffer(
        TwoFactorBaseModel.from_calibrated_parameters(
            config["parameters"], seed=args.seed
        ),
        buffer_size=args.buffer_size,
    )
    policy = (
        SAC.load(args.checkpoint, device="cpu")
        if args.algorithm == "sac"
        else PPO.load(args.checkpoint, device="cpu")
    )
    intrinsic = RollingIntrinsicAgent(
        GasStorage(**storage_kwargs),
        grid_points=args.grid_points,
        injection_costs=args.injection_costs,
        withdrawal_costs=args.withdrawal_costs,
        decoder_backend=args.decoder_backend,
    )
    started = perf_counter()
    results = compare_paths(
        price_buffer,
        policy,
        intrinsic,
        storage_kwargs,
        episodes=args.episodes,
        injection_costs=args.injection_costs,
        withdrawal_costs=args.withdrawal_costs,
        decoder_backend=args.decoder_backend,
    )
    per_mwh = results / storage_kwargs["_capacity"]
    difference = per_mwh[:, 1] - per_mwh[:, 0]
    print(
        f"{args.episodes} paired fresh episodes; "
        f"{args.grid_points} inventory grid points; "
        f"elapsed {perf_counter() - started:.1f} s"
    )
    print(
        f"{args.algorithm.upper()}: {per_mwh[:, 0].mean():.3f} "
        "EUR/MWh of capacity"
    )
    print(
        "Rolling intrinsic (grid approximation): "
        f"{per_mwh[:, 1].mean():.3f} EUR/MWh of capacity"
    )
    print(
        f"Rolling intrinsic minus {args.algorithm.upper()}: "
        f"{difference.mean():+.3f} EUR/MWh"
    )
    if args.episodes > 1:
        standard_error = difference.std(ddof=1) / np.sqrt(args.episodes)
        print(f"Paired standard error: {standard_error:.3f} EUR/MWh")


if __name__ == "__main__":
    main()
