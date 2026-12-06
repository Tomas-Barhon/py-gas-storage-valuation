"""Training rewards use storage-value units; evaluation still uses euros."""

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from py_gas_storage_valuation.agents.reward_scaling import FixedRewardScale


class _EuroRewardEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 1, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return (
            np.zeros(1, dtype=np.float32),
            250_000.0,
            True,
            False,
            {"phys_cf": 250_000.0},
        )


def _vector_env(reward_unit_eur: float) -> FixedRewardScale:
    return FixedRewardScale(
        DummyVecEnv([lambda: Monitor(_EuroRewardEnv())]),
        reward_unit_eur=reward_unit_eur,
    )


@pytest.mark.parametrize("reward_unit_eur", [0, -1, np.inf, np.nan])
def test_reward_scale_rejects_invalid_unit(reward_unit_eur: float):
    env = DummyVecEnv([lambda: Monitor(_EuroRewardEnv())])
    try:
        with pytest.raises(ValueError, match="positive and finite"):
            FixedRewardScale(env, reward_unit_eur=reward_unit_eur)
    finally:
        env.close()


def test_sac_receives_capacity_scaled_reward_but_selects_best_on_raw_euros(
    tmp_path,
):
    train_env = _vector_env(250_000)
    evaluation_env = _vector_env(1)
    try:
        train_obs = train_env.reset()
        evaluation_obs = evaluation_env.reset()
        np.testing.assert_array_equal(train_obs, evaluation_obs)
        _, scaled, _, train_info = train_env.step(np.zeros((1, 1)))
        _, raw, _, eval_info = evaluation_env.step(np.zeros((1, 1)))
        np.testing.assert_array_equal(scaled, [1])
        np.testing.assert_array_equal(raw, [250_000])
        for info in (train_info[0], eval_info[0]):
            assert info["phys_cf"] == 250_000
            assert info["episode"]["r"] == 250_000

        model = SAC(
            "MlpPolicy", train_env, learning_starts=10, buffer_size=16, seed=4
        )
        callback = EvalCallback(
            evaluation_env,
            best_model_save_path=str(tmp_path),
            eval_freq=2,
            n_eval_episodes=2,
        )
        model.learn(total_timesteps=4, callback=callback)
        assert callback.best_mean_reward == 250_000
        assert (tmp_path / "best_model.zip").is_file()
        assert model.replay_buffer is not None
        np.testing.assert_array_equal(model.replay_buffer.rewards[:4], 1)
    finally:
        train_env.close()
        evaluation_env.close()
