"""SAC must scale observations inside its saved policy, not the environment."""

from typing import cast

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import SAC

from main import auction_storage_kwargs
from py_gas_storage_valuation.agents.observation_scaling import (
    GasStorageObservationScaler,
)
from py_gas_storage_valuation.data.storage import GasStorage
from py_gas_storage_valuation.envs.gas_storage_env import GasStorageEnv
from py_gas_storage_valuation.prices.price_buffer import ForwardCurvePathBuffer


def test_scaler_preserves_signs_and_masked_quotes():
    space = gym.spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
    scaler = GasStorageObservationScaler(
        space, capacity_mwh=100_000, reference_price_eur_per_mwh=50
    )
    observations = torch.tensor(
        [[0.5, -1.0, 50_000, -500_000, 50, 0, -25_000, 75_000]],
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        scaler(observations),
        torch.tensor(
            [[0.5, -1.0, 0.5, -0.1, 1, 0, -0.25, 0.75]],
            dtype=torch.float32,
        ),
    )
    assert "inverse_scales" in scaler.state_dict()


@pytest.mark.parametrize(
    "capacity,reference", [(0, 50), (100, 0), (1, np.inf)]
)
def test_scaler_rejects_invalid_units(capacity: float, reference: float):
    space = gym.spaces.Box(-np.inf, np.inf, shape=(28,), dtype=np.float32)
    with pytest.raises(ValueError):
        GasStorageObservationScaler(
            space,
            capacity_mwh=capacity,
            reference_price_eur_per_mwh=reference,
        )


class _Paths:
    def get_path(self) -> np.ndarray:
        path = np.zeros((12, 12, 2), dtype=np.float32)
        for month in range(12):
            path[month, month:, :] = 50
        return path


def test_sac_actor_critic_and_reloaded_checkpoint_use_same_scales(tmp_path):
    env = GasStorageEnv(
        GasStorage(**auction_storage_kwargs()),
        cast(ForwardCurvePathBuffer, _Paths()),
    )
    observation, _ = env.reset()
    original = observation.copy()
    model = SAC(
        "MlpPolicy",
        env,
        policy_kwargs={
            "features_extractor_class": GasStorageObservationScaler,
            "features_extractor_kwargs": {
                "capacity_mwh": 250_000,
                "reference_price_eur_per_mwh": 50,
            },
        },
        device="cpu",
        seed=42,
    )
    try:
        actor = model.policy.actor.features_extractor
        critic = model.policy.critic.features_extractor
        assert isinstance(actor, GasStorageObservationScaler)
        assert isinstance(critic, GasStorageObservationScaler)
        torch.testing.assert_close(
            actor(torch.tensor(observation)).detach(),
            critic(torch.tensor(observation)).detach(),
        )
        assert actor(torch.tensor(observation))[2].item() == 0
        np.testing.assert_array_equal(observation, original)

        checkpoint = tmp_path / "scaled_sac.zip"
        model.save(checkpoint)
        restored = SAC.load(checkpoint, device="cpu")
        assert isinstance(
            restored.policy.actor.features_extractor,
            GasStorageObservationScaler,
        )
        torch.testing.assert_close(
            restored.policy.actor.features_extractor.inverse_scales,
            actor.inverse_scales,
        )
        np.testing.assert_array_equal(
            model.predict(observation, deterministic=True)[0],
            restored.predict(observation, deterministic=True)[0],
        )
    finally:
        env.close()
