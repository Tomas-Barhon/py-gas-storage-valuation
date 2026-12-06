import math
from argparse import ArgumentParser, BooleanOptionalAction
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.logger import TensorBoardOutputFormat

from py_gas_storage_valuation.agents.observation_scaling import (
    GasStorageObservationScaler,
)
from py_gas_storage_valuation.agents.reward_scaling import FixedRewardScale
from py_gas_storage_valuation.data.storage import (
    StorageOperatingRights,
)
from py_gas_storage_valuation.envs.feasible_schedule import DecoderBackend
from py_gas_storage_valuation.envs.gas_storage_env import (
    dummy_vectorize_gas_storage_env,
)
from py_gas_storage_valuation.prices.models import TwoFactorBaseModel
from py_gas_storage_valuation.prices.price_buffer import ForwardCurvePathBuffer
from py_gas_storage_valuation.utils.profiling import Timer

# December 1, 2026 yearly-standard tender (April 2027–March 2028).
# https://www.czgs.cz/files/20261201-auction-conditions-yearly-standard-26.pdf
# Inventory-dependent curves are Annex 1 of the linked contract:
# https://www.czgs.cz/files/yearly-standard-en-sample-no26.pdf
AUCTION_CAPACITY_MWH = 250_000.0
AUCTION_STARTING_PRICE_CZK_PER_MWH_YEAR = 36.0
# ECB reference rate on the auction date: CZK per EUR.
# https://www.ecb.europa.eu/rss/fxref-czk.html
EUR_CZK_ON_AUCTION_DATE = 24.357


class CapacityNormalizedEvalCallback(EvalCallback):
    """Log the evaluation P&L per MWh alongside SB3's raw-EUR reward."""

    def __init__(self, *args: Any, capacity_mwh: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not math.isfinite(capacity_mwh) or capacity_mwh <= 0:
            raise ValueError("Capacity must be positive and finite.")
        self.capacity_mwh = capacity_mwh

    def _on_step(self) -> bool:
        continue_training = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            for output in self.logger.output_formats:
                if isinstance(output, TensorBoardOutputFormat):
                    output.writer.add_scalar(
                        "eval/mean_reward_eur_per_mwh_capacity",
                        self.last_mean_reward / self.capacity_mwh,
                        self.num_timesteps,
                    )
                    output.writer.flush()
        return continue_training


def auction_storage_kwargs() -> dict:
    """The tender's firm daily rights, by fraction of working gas volume."""
    rights = StorageOperatingRights(
        max_injection_mwh_per_day=2_650.0,
        max_withdrawal_mwh_per_day=3_250.0,
        injection_bin_upper_thresholds=np.array(
            [0.07, 0.18, 0.81, 0.90, 0.95, 1.0]
        ),
        withdrawal_bin_upper_thresholds=np.array([0.12, 0.31, 0.86, 1.0]),
        injection_rates=np.array([0.48, 0.72, 1.0, 0.76, 0.61, 0.21]),
        withdrawal_rates=np.array([0.40, 0.65, 1.0, 0.50]),
    )
    return {"_capacity": AUCTION_CAPACITY_MWH, "_operating_rights": rights}


def evaluate_saved_policy(
    checkpoint: Path,
    parameters: dict,
    storage_kwargs: dict,
    *,
    buffer_size: int,
    n_episodes: int,
    seed: int | None = None,
    decoder_backend: DecoderBackend = "numba",
    algorithm: str = "ppo",
    device: str = "auto",
) -> float:
    """Estimate the saved policy's P&L per MWh on independent paths."""
    final_buffer = ForwardCurvePathBuffer(
        TwoFactorBaseModel.from_calibrated_parameters(parameters, seed=seed),
        buffer_size=buffer_size,
    )
    final_env = dummy_vectorize_gas_storage_env(
        price_buffer=final_buffer,
        num_envs=min(8, n_episodes),
        decoder_backend=decoder_backend,
        **storage_kwargs,
    )
    try:
        if algorithm == "sac":
            best_model = SAC.load(checkpoint, device=device)
        elif algorithm == "ppo":
            best_model = PPO.load(checkpoint, device=device)
        else:
            raise ValueError(f"Unknown training algorithm: {algorithm}")
        mean_reward, _ = evaluate_policy(
            best_model,
            final_env,
            n_eval_episodes=n_episodes,
            deterministic=True,
        )
    finally:
        final_env.close()
    if isinstance(mean_reward, list):
        raise TypeError("Expected a scalar mean reward from evaluate_policy.")
    return float(mean_reward) / storage_kwargs["_capacity"]


def main(argv: list[str] | None = None):
    parser = ArgumentParser(description="Train a gas-storage RL agent.")
    parser.add_argument("--algorithm", choices=("sac", "ppo"), default="ppo")
    parser.add_argument("--timesteps", type=int, default=3_000_000)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--final-eval-episodes", type=int, default=10_000)
    parser.add_argument(
        "--scale-observations", action=BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--scale-rewards", action=BooleanOptionalAction, default=None
    )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument(
        "--gradient-steps",
        type=int,
        default=2,
        help="SAC updates per vectorized step (collects num-envs samples).",
    )
    parser.add_argument(
        "--learning-starts",
        type=int,
        default=1000,
        help="Number of transitions collected before SAC starts learning.",
    )
    parser.add_argument("--ppo-n-steps", type=int, default=24)
    parser.add_argument("--ppo-ent-coef", type=float, default=0.01)
    parser.add_argument("--ppo-batch-size", type=int, default=256)
    parser.add_argument("--ppo-n-epochs", type=int, default=10)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--decoder-backend", choices=("numba", "python"), default="numba"
    )
    args = parser.parse_args(argv)
    if args.learning_rate is None:
        args.learning_rate = 3e-4 if args.algorithm == "ppo" else 1e-4
    if args.scale_observations is None:
        args.scale_observations = args.algorithm == "ppo"
    if args.scale_rewards is None:
        args.scale_rewards = args.algorithm == "ppo"
    if args.device is None:
        args.device = "cpu" if args.algorithm == "ppo" else "auto"
    if args.final_eval_episodes <= 0:
        parser.error("--final-eval-episodes must be positive")
    if args.gradient_steps <= 0:
        parser.error("--gradient-steps must be positive")
    if args.learning_starts < 0:
        parser.error("--learning-starts must be nonnegative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite")
    if not math.isfinite(args.gamma) or not 0 < args.gamma <= 1:
        parser.error("--gamma must be in (0, 1]")
    if args.num_envs <= 0 or args.buffer_size <= 0:
        parser.error("--num-envs and --buffer-size must be positive")
    if (
        args.ppo_n_steps < 2
        or not math.isfinite(args.ppo_ent_coef)
        or args.ppo_ent_coef < 0
    ):
        parser.error("PPO steps must be >= 2 and entropy coefficient >= 0")
    if args.ppo_batch_size < 2 or args.ppo_n_epochs < 1:
        parser.error("PPO batch size must be >= 2 and epochs must be positive")

    config = yaml.safe_load(
        Path("configs/forward_model_params.yaml").read_text(encoding="utf-8")
    )
    if config["model"] != "two_factor":
        raise ValueError(f"Unknown forward model: {config['model']}")
    simulator = TwoFactorBaseModel.from_calibrated_parameters(
        config["parameters"], seed=args.seed
    )
    price_buffer = ForwardCurvePathBuffer(
        simulator, buffer_size=args.buffer_size
    )
    storage_kwargs = auction_storage_kwargs()
    vectorized_env = dummy_vectorize_gas_storage_env(
        price_buffer=price_buffer,
        num_envs=args.num_envs,
        decoder_backend=args.decoder_backend,
        **storage_kwargs,
    )
    evaluation_buffer = ForwardCurvePathBuffer(
        TwoFactorBaseModel.from_calibrated_parameters(
            config["parameters"],
            seed=None if args.seed is None else args.seed + 1,
        ),
        buffer_size=args.buffer_size,
    )
    evaluation_env = dummy_vectorize_gas_storage_env(
        price_buffer=evaluation_buffer,
        num_envs=min(8, args.eval_episodes),
        decoder_backend=args.decoder_backend,
        **storage_kwargs,
    )
    if args.scale_rewards:
        vectorized_env = FixedRewardScale(
            vectorized_env, reward_unit_eur=storage_kwargs["_capacity"]
        )
        # Match the wrapper type, but retain raw EUR for checkpoint selection.
        evaluation_env = FixedRewardScale(evaluation_env, reward_unit_eur=1.0)

    policy_kwargs = None
    if args.scale_observations:
        reference_price = float(np.mean(config["parameters"]["initial_mean"]))
        policy_kwargs = {
            "features_extractor_class": GasStorageObservationScaler,
            "features_extractor_kwargs": {
                "capacity_mwh": storage_kwargs["_capacity"],
                "reference_price_eur_per_mwh": reference_price,
            },
        }
    run_dir = args.run_dir or (
        Path("run_logs")
        / f"{args.algorithm}_gas_storage"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    evaluation_callback = CapacityNormalizedEvalCallback(
        evaluation_env,
        capacity_mwh=storage_kwargs["_capacity"],
        best_model_save_path=str(run_dir),
        log_path=str(run_dir),
        eval_freq=max(min(args.eval_freq, args.timesteps) // args.num_envs, 1),
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        verbose=1,
    )

    with Timer(f"Training {args.algorithm.upper()} agent"):
        if args.algorithm == "sac":
            agent = SAC(
                "MlpPolicy",
                vectorized_env,
                policy_kwargs=policy_kwargs,
                seed=args.seed,
                gradient_steps=args.gradient_steps,
                learning_starts=args.learning_starts,
                device=args.device,
                verbose=1,
                tensorboard_log=str(run_dir),
                gamma=args.gamma,
                learning_rate=args.learning_rate,
            )
        else:
            agent = PPO(
                "MlpPolicy",
                vectorized_env,
                policy_kwargs=policy_kwargs,
                seed=args.seed,
                n_steps=args.ppo_n_steps,
                batch_size=min(
                    args.ppo_batch_size, args.ppo_n_steps * args.num_envs
                ),
                n_epochs=args.ppo_n_epochs,
                ent_coef=args.ppo_ent_coef,
                device=args.device,
                verbose=1,
                tensorboard_log=str(run_dir),
                gamma=args.gamma,
                learning_rate=args.learning_rate,
            )
        agent.learn(
            total_timesteps=args.timesteps, callback=evaluation_callback
        )
    checkpoint = run_dir / "best_model.zip"
    print(f"Best evaluation checkpoint: {checkpoint}")

    with Timer(f"Final evaluation of best {args.algorithm.upper()} agent"):
        value_per_mwh = evaluate_saved_policy(
            checkpoint,
            config["parameters"],
            storage_kwargs,
            buffer_size=args.buffer_size,
            n_episodes=args.final_eval_episodes,
            seed=None if args.seed is None else args.seed + 2,
            decoder_backend=args.decoder_backend,
            algorithm=args.algorithm,
            device=args.device,
        )
    # TODO: later remove this just for testing
    print(
        f"Estimated storage value: {value_per_mwh:.4f} EUR/MWh of capacity "
        f"({args.final_eval_episodes:,} fresh episodes)"
    )
    starting_price_eur = (
        AUCTION_STARTING_PRICE_CZK_PER_MWH_YEAR / EUR_CZK_ON_AUCTION_DATE
    )
    margin_eur = value_per_mwh - starting_price_eur
    print(
        "Auction starting price: "
        f"{AUCTION_STARTING_PRICE_CZK_PER_MWH_YEAR:.0f} CZK/MWh/year "
        f"= {starting_price_eur:.2f} EUR/MWh/year "
        f"(ECB 2026-12-01: 1 EUR = {EUR_CZK_ON_AUCTION_DATE:.3f} CZK)"
    )
    print(
        f"Value minus auction starting price: {margin_eur:+.4f} "
        "EUR/MWh of capacity for the one-year storage period"
    )


if __name__ == "__main__":
    main()
