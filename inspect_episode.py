"""Replay a saved policy in one independently simulated human-mode episode."""

from __future__ import annotations

from argparse import ArgumentParser
from contextlib import suppress
from pathlib import Path
from time import sleep

import yaml
from stable_baselines3 import PPO, SAC

from main import auction_storage_kwargs
from py_gas_storage_valuation.data.storage import GasStorage
from py_gas_storage_valuation.envs.gas_storage_env import GasStorageEnv
from py_gas_storage_valuation.prices.models import TwoFactorBaseModel
from py_gas_storage_valuation.prices.price_buffer import ForwardCurvePathBuffer


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description="Inspect a saved gas-storage policy.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--algorithm", choices=("sac", "ppo"), default="ppo")
    parser.add_argument(
        "--parameters",
        type=Path,
        default=Path("configs/forward_model_params.yaml"),
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--buffer-size", type=int, default=32)
    parser.add_argument("--pace", type=float, default=0.4)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument(
        "--decoder-backend", choices=("numba", "python"), default="numba"
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Exit after the last episode instead of waiting for Enter.",
    )
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.buffer_size < 1 or args.pace < 0:
        parser.error("episodes and buffer size must be positive; pace >= 0")
    config = yaml.safe_load(args.parameters.read_text(encoding="utf-8"))
    if config["model"] != "two_factor":
        raise ValueError(f"Unknown forward model: {config['model']}")
    policy = (
        PPO.load(args.checkpoint, device="cpu")
        if args.algorithm == "ppo"
        else SAC.load(args.checkpoint, device="cpu")
    )
    buffer = ForwardCurvePathBuffer(
        TwoFactorBaseModel.from_calibrated_parameters(config["parameters"]),
        buffer_size=args.buffer_size,
    )
    env = GasStorageEnv(
        GasStorage(**auction_storage_kwargs()),
        buffer,
        render_mode="human",
        dashboard_host=args.host,
        dashboard_port=args.port,
        decoder_backend=args.decoder_backend,
    )
    try:
        for episode in range(args.episodes):
            observation, _ = env.reset(
                options={"policy_label": args.checkpoint.name}
            )
            if episode == 0:
                print(f"Dashboard: {env.dashboard_url}", flush=True)
            done = False
            while not done:
                action, _ = policy.predict(observation, deterministic=True)
                observation, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                if args.pace:
                    sleep(args.pace)
            print(
                f"Episode {episode + 1}: cumulative P&L "
                f"€{env.accumulated_pnl:,.2f}",
                flush=True,
            )
        if not args.no_wait:
            with suppress(EOFError):
                input("Replay ready. Press Enter to close the dashboard.\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
